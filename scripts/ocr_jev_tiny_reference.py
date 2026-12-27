#!/usr/bin/env python3
"""Regenerates the fixture of tests/integration/ocr_jev_tiny.rs.

It writes a tiny random MiniCPM-OCR-Jev with the published config fields, tensor names and dtypes, and llama.cpp's
conversion of it. The published recipe then scores a few texts against synthetic pages in F32: OpenBMB's prompt
(`build_prompt`) and white padding (`to_data_url`) with Transformers' `Qwen3_5ForSequenceClassification`. The class
logits are recorded with how far a set of mistakes moves their difference; it fails when a mistake is too close to be seen.

usage: ocr_jev_tiny_reference.py --llama <llama.cpp checkout>
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from PIL import Image

import llama_cpp_tiny_reference as llama_cpp
from llama_cpp_tiny_reference import rand
from small_vlm_tiny_reference import HIDDEN, LightOnOcr3, picture

FIXTURE = llama_cpp.ROOT / "crates/inference/tests/fixtures/ocr_jev_tiny"
SEED = 20261227
# the least a mistake may move the difference of the logits, against the 5e-3 the CPU test allows
VISIBLE = 0.05
# further apart, a probability is too near 0 or 1 to tell the logits from
LARGEST = 6.0
MAX_ASPECT_RATIO = 199.0
PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
INSTRUCTION = (
    "第一张图是原图，第二张图是上述 OCR 文本渲染得到的图片。\n"
    "请判断该 OCR 文本及其对应渲染图是否与原图内容一致。\n"
    "这是一个二分类任务：一致标为 1，不一致标为 0。"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
# each a text, the page's width and height, and the render's; the last page is long enough to be padded
CASES = [
    ("Hello there 42", (150, 90), (260, 180)),
    ("\n 总计 $x_1 < 3$ \n", (70, 300), (144, 124)),
    ("a line", (1000, 3), (180, 60)),
]


class OcrJev(LightOnOcr3):
    def text_config(self):
        return super().text_config() | {
            "mtp_num_hidden_layers": 1,
            "pad_token_id": self.token("<|endoftext|>"),
            "tie_word_embeddings": False,
        }

    def config(self):
        return super().config() | {
            "problem_type": "single_label_classification",
            "tie_word_embeddings": False,
        }

    def weights(self):
        return super().weights() | {"score.weight": rand(2, HIDDEN, std=0.3)}

    def load(self):
        from transformers import Qwen3_5ForSequenceClassification

        self.load_processor()
        self.load_model(Qwen3_5ForSequenceClassification, torch.float32, "cpu")

    def text_source(self, llama):
        return self.with_config(
            self.config() | {"architectures": ["MiniCPMOCRForSequenceClassification"]}
        )

    def mmproj_source(self):
        return self.text_source(None)

    @torch.no_grad()
    def score(self, prompt, images, at=-1):
        inputs = dict(self.processor(text=[prompt], images=images, return_tensors="pt"))
        inputs.pop("attention_mask")
        inputs = {
            k: v[:, : at + 1]
            if at != -1 and k in ("input_ids", "mm_token_type_ids")
            else v
            for k, v in inputs.items()
        }
        return inputs["input_ids"][0].tolist(), self.model(**inputs).logits[0].float()


def padded(image):
    """`to_data_url` of the authors' SDK."""
    width, height = image.size
    longest, shortest = max(width, height), max(1, min(width, height))
    if longest / shortest <= MAX_ASPECT_RATIO:
        return image
    side = max(shortest, int(longest / MAX_ASPECT_RATIO + 0.999999))
    canvas = Image.new(
        "RGB", (width, side) if width >= height else (side, height), "white"
    )
    canvas.paste(image, ((canvas.width - width) // 2, (canvas.height - height) // 2))
    return canvas


def build_prompt(text, instruction=INSTRUCTION, suffix=SUFFIX, after_image="\n"):
    """`build_prompt` of the authors' `infer_vllm.py`."""
    return (
        f"<|im_start|>user\n{PLACEHOLDER}{after_image}OCR文本：\n{text}\n{PLACEHOLDER}{after_image}"
        f"{instruction}{suffix}"
    )


def stretched(image):
    """A long image made readable by a resize in place of the padding."""
    width, height = image.size
    return image.resize((width, max(height, width // 100)))


def record(model, llama):
    model.write()
    model.load()
    cases, wrong = [], {}
    for text, page, render in CASES:
        images = [picture(*page), picture(*render)]
        pair = [padded(image) for image in images]
        ids, logits = model.score(build_prompt(text), pair)
        if (logits[1] - logits[0]).abs() > LARGEST:
            return None
        cases.append(
            {
                "text": text,
                "images": [page, render],
                "tokens": len(ids),
                "logits": logits.tolist(),
            }
        )
        mistakes = {
            "the images swapped": lambda: model.score(build_prompt(text), pair[::-1]),
            "no newline after an image": lambda: model.score(
                build_prompt(text, after_image=""), pair
            ),
            "no empty thinking": lambda: model.score(
                build_prompt(text, suffix="<|im_end|>\n<|im_start|>assistant\n"), pair
            ),
            "the prompt's last newline dropped": lambda: model.score(
                build_prompt(text, suffix=SUFFIX[:-1]), pair
            ),
            "the token before the last pooled": lambda: model.score(
                build_prompt(text), pair, at=-2
            ),
            "the text stripped": lambda: model.score(build_prompt(text.strip()), pair),
            "the padding a resize": lambda: model.score(
                build_prompt(text), [stretched(image) for image in images]
            ),
            "the classes swapped": lambda: (None, logits.flip(0)),
        }
        apart = lambda scored: (scored[1] - scored[0]).item()
        for name, mistake in mistakes.items():
            wrong[name] = max(
                wrong.get(name, 0.0), abs(apart(mistake()[1]) - apart(logits))
            )
        for name, mistake in model.model_mistakes().items():
            with mistake():
                moved = model.score(build_prompt(text), pair)[1]
            wrong[name] = max(wrong.get(name, 0.0), abs(apart(moved) - apart(logits)))
    print(
        {name: round(by, 3) for name, by in wrong.items()},
        [case["logits"] for case in cases],
    )
    if min(wrong.values()) < VISIBLE:
        return None
    (model.out / "golden.json").write_text(
        json.dumps({"cases": cases, "wrong": wrong}, ensure_ascii=False) + "\n"
    )
    with model.text_source(llama) as source:
        llama_cpp.convert(llama, source, model.GGUF_PRE, model.out / "model.gguf")
    with model.mmproj_source() as source:
        llama_cpp.convert(
            llama, source, model.GGUF_PRE, model.out / "mmproj.gguf", flags=["--mmproj"]
        )
    return cases


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--llama", type=Path, required=True)
    args = parser.parse_args()
    for seed in itertools.count(SEED):
        torch.manual_seed(seed)
        if record(OcrJev(FIXTURE), args.llama):
            break


if __name__ == "__main__":
    main()
