#!/usr/bin/env python3
"""Regenerates the fixtures of tests/integration/clef_tiny.rs.

It writes tiny random Clef checkpoints with the published config fields, file layout, tensor names and dtypes: the joint
decision head over Qwen3.5 (Clef), Qwen4 MoE (Clef 2) and Qwen3-Omni (Clef Omni), and llama.cpp's conversion of each
with its projector. The answers to REQUESTS are recorded in F32 on the CPU: llama.cpp's server's for the first two, and
for Clef Omni those of the published model's own code over transformers, whose audio encoder llama.cpp follows loosely.

usage: clef_tiny_reference.py --llama <llama.cpp checkout> --build <its build dir> [--only clef|clef2|clef_omni]
           [--published <joint_schema_model.py of Cloudflare/clef-omni>]     (for clef_omni; read it first)
"""

import argparse
import base64
import importlib.util
import io
import itertools
import json
import math
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, Qwen3OmniMoeThinkerForConditionalGeneration

import llama_cpp_tiny_reference as llama_cpp
from lfm2_embedding_parity import post, wait_ready
from llama_cpp_tiny_reference import VOCAB, rand
from qwen4exp_tiny_parity import CONFIG as QWEN4
from small_vlm_tiny_reference import HIDDEN, LightOnOcr3, Qwen3Omni, layer_norm, linear_weights, picture, sound

FIXTURES = llama_cpp.ROOT / "crates/inference/tests/fixtures/clef_tiny"
SEED = 20261230
PORT = 18531
BATCH = 4096
RATE = 16000
HEAD = {"width": 32, "routing_layers": 1, "layers": 2, "heads": 4, "feedforward": 48}
# the best option of a question may not be this sure, or the others tell nothing
SUREST = 0.97
# of eight rotary frequencies, one for each: llama.cpp leaves the positions out of one that no section claims
SECTIONS = [3, 3, 2]
# and the options of one lie at least this far from even
UNEVEN = 0.03

STATE = {"zeta": [1, 2.5, None], "alpha": {"note": "it came <<clef:sep>> late", "id": 7}}
QUESTIONS = {
    "topic": {"type": "choice", "instructions": "What is it about?", "criteria": {
        "delivery": "a parcel or an order", "weather": "rain or storms", "sport": None}},
    "severity": {"type": "score", "instructions": "How bad is it?", "criteria": ["fine", "a small annoyance", "very bad"]},
    "late": {"type": "noul", "instructions": {"ask": "Was it late?"}},
}
# each a state, the questions asked together, and the media in the request's order: a picture's size or a clip's samples
REQUESTS = [
    (STATE, ["topic", "severity", "late"], []),
    ("A short note.", ["late"], []),
    # read at their own size, unlike the last
    ("See the picture.", ["topic", "late"], [(320, 256)]),
    ({"seen": True}, ["severity", "topic"], [(288, 416), (320, 256)]),
    ("See the picture.", ["topic", "late"], [(150, 90)]),
]
# what Clef Omni is asked: its published code has no marker to protect, so none is spelled
HEARD = [
    ({"zeta": [1, 2.5, None], "alpha": {"note": "it came late", "id": 7}}, ["topic", "severity", "late"], []),
    *REQUESTS[1:],
    ("Listen.", ["topic", "late"], [11200]),
    # longer than the audio encoder's attention window of eight seconds
    ("Listen.", ["topic", "late"], [192000]),
    # the model reads the pictures ahead of the clips, whatever the request's order. transformers pads a shorter clip to
    # the longest with silence, which its last frame hears and ours does not: these are of one length
    ({"seen": True}, ["severity", "late"], [11200, (320, 256), 11200]),
]


def attention(prefix, width):
    return {
        f"{prefix}.in_proj_weight": rand(3 * width, width, std=0.3), f"{prefix}.in_proj_bias": rand(3 * width),
        f"{prefix}.out_proj.weight": rand(width, width, std=0.3), f"{prefix}.out_proj.bias": rand(width),
    }


def head_weights():
    width, ff = HEAD["width"], HEAD["feedforward"]
    t = {f"{name}.weight": rand(width, HIDDEN, std=0.3) for name in [
        "memory_projection", "question_projection", "option_question_projection", "global_projection",
        "option_context_projection", "option_lexical_projection"]}
    t |= layer_norm("hidden_norm", HIDDEN)
    for name in ["option_summary_norm", "field_norm", "option_norm"]:
        t |= layer_norm(name, width)
    t["type_embedding.weight"] = rand(3, width, std=0.5)
    for layer in range(HEAD["routing_layers"]):
        p = f"evidence_layers.{layer}"
        t |= attention(f"{p}.attention", width)
        for name in ["query_norm", "memory_norm", "feedforward_norm"]:
            t |= layer_norm(f"{p}.{name}", width)
        t |= linear_weights(f"{p}.feedforward.0", ff, width, std=0.3)
        t |= linear_weights(f"{p}.feedforward.3", width, ff, std=0.3)
    for layer in range(HEAD["layers"]):
        p = f"layers.{layer}"
        t |= attention(f"{p}.self_attn", width) | attention(f"{p}.multihead_attn", width)
        for name in ["norm1", "norm2", "norm3"]:
            t |= layer_norm(f"{p}.{name}", width)
        t |= linear_weights(f"{p}.linear1", ff, width, std=0.3) | linear_weights(f"{p}.linear2", width, ff, std=0.3)
    t |= linear_weights("residual_scorer.0", width, 4 * width, std=0.3)
    t |= linear_weights("residual_scorer.3", 1, width, std=0.5)
    # the published ones are near the first; the second is past the limit the code clamps to
    return t | {"prior_logit_scale": torch.tensor(1.4), "joint_logit_scale": torch.tensor(5.0),
                "residual_gate": torch.tensor(-2.0)}


class Clef:
    """What each model has beside its trunk."""

    TEXT_FLAGS = ()
    REQUESTS = REQUESTS

    def write(self):
        super().write()
        config = HEAD | {"hidden_size": HIDDEN}
        (self.out / "joint_head_config.json").write_text(json.dumps(config, indent=1) + "\n")
        weights = {
            name: t if t.ndim == 0 else t.to(torch.bfloat16).contiguous() for name, t in head_weights().items()}
        save_file(weights, self.out / "joint_head.safetensors", metadata={"format": "pt"})


class Clef1(Clef, LightOnOcr3):
    # llama.cpp's own budget for the projector, whose converter leaves the processor's out
    IMAGE_PROCESSOR = LightOnOcr3.IMAGE_PROCESSOR | {"size": {"longest_edge": 4096 * 32 * 32, "shortest_edge": 8 * 32 * 32}}

    def text_config(self):
        return super().text_config() | {"tie_word_embeddings": False}

    def config(self):
        return super().config() | {"tie_word_embeddings": False}

    TIED_HEAD = False


class Clef2(Clef1):
    """Qwen4 MoE's text model, with the layers and the lookup tables `transformers` makes for its config."""

    GGUF_PRE = "qwen4"
    LEFT_OUT = ("architectures", "vocab_size")

    def text_config(self):
        fields = {k: v for k, v in QWEN4.items() if k not in self.LEFT_OUT}
        return fields | {
            "model_type": "qwen4_moe_text", "dtype": "bfloat16", "vocab_size": VOCAB, "hidden_size": HIDDEN,
            "ple_embed_dim": HIDDEN, "eos_token_id": self.token("<|endoftext|>"), "bos_token_id": None,
            "mtp_num_hidden_layers": 1, "tie_word_embeddings": False, "attention_bias": False, "hidden_act": "silu",
            # past every prompt here: beyond it only paged attention selects keys
            "indexer_budget": 2048,
            "rope_parameters": QWEN4["rope_parameters"] | {"mrope_section": SECTIONS}}

    def config(self):
        return super().config() | {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe"}

    def text_weights(self):
        from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig

        fields = self.text_config() | {"model_type": "qwen4_exp_text"}
        model = Qwen4ExpForCausalLM(Qwen4ExpTextConfig(**fields)).to(torch.float32)
        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            t = load_file(Path(folder) / "model.safetensors")
        # the published init is too small for a tiny model to say much
        t = {name: rand(*v.shape, std=0.3) if v.is_floating_point() and v.ndim > 1 else v for name, v in t.items()}
        t = {name.replace("model.", "model.language_model.", 1): v for name, v in t.items()}
        # what the head leaves unread
        mtp = {f"mtp.{name}.weight": rand(HIDDEN, HIDDEN) for name in ["fc_embedding", "fc_hidden"]}
        return t | mtp

    def stored(self, name, tensor):
        return super().stored(name, tensor) if tensor.is_floating_point() else tensor


class ClefOmni(Clef, Qwen3Omni):
    REQUESTS = HEARD

    def config(self):
        config = super().config()
        config["thinker_config"]["text_config"]["rope_scaling"]["mrope_section"] = SECTIONS
        return config

    def write(self):
        super().write()
        # published with the fast tokenizer alone
        AutoTokenizer.from_pretrained(self.out).backend_tokenizer.save(str(self.out / "tokenizer.json"))
        for name in ["vocab.json", "merges.txt"]:
            (self.out / name).unlink()


def published_answers(module, checkpoint, requests):
    """What the published `joint_schema_model.py` answers over the checkpoint's thinker, in F32."""
    spec = importlib.util.spec_from_file_location("joint_schema_model", module)
    joint = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = joint
    spec.loader.exec_module(joint)
    config = AutoConfig.from_pretrained(checkpoint).thinker_config
    thinker = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(checkpoint, config=config, dtype=torch.float32)
    head = joint.JointSchemaHead(**json.loads((checkpoint / "joint_head_config.json").read_text()))
    head.load_state_dict(load_file(checkpoint / "joint_head.safetensors"), strict=True)
    model, processor = joint.ClefModel(thinker, head.float()).eval(), AutoProcessor.from_pretrained(checkpoint)
    replies = []
    for state, questions, media in requests:
        record = {"state": state, "questions": {name: QUESTIONS[name] for name in questions}, "images": [], "audio": []}
        for i, shape in enumerate(media):
            if isinstance(shape, tuple):
                record["images"].append(medium(shape, i))
            else:
                record["audio"].append(pcm(shape, i).astype(np.float32) / 32768)
        encoded = joint.encode_record(processor.tokenizer, record, processor=processor)
        with torch.inference_mode():
            logits = model(joint.collate_records([encoded], 0, "cpu"))[0]
        answers = {}
        for question, scores in zip(encoded.questions, logits):
            values = dict(zip(question.option_ids, scores.softmax(-1).tolist()))
            answers[question.question_id] = {"noul": values["true"]} if "true" in values else {"probabilities": values}
        replies.append({"answers": answers, "usage": {"input_tokens": len(encoded.input_ids)}})
    return replies


MODELS = {"clef": Clef1, "clef2": Clef2, "clef_omni": ClefOmni}


def data_url(kind, data):
    return f"data:{kind};base64,{base64.b64encode(data).decode()}"


def pcm(samples, pitch):
    return (sound(samples, pitch, RATE, 0.0) * 32767).astype("<i2")


def medium(shape, pitch):
    """A picture or a clip of the test, as the request carries it."""
    out = io.BytesIO()
    if isinstance(shape, tuple):
        picture(*shape).save(out, "PNG")
        return data_url("image/png", out.getvalue())
    with wave.open(out, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(RATE)
        clip.writeframes(pcm(shape, pitch).tobytes())
    return data_url("audio/wav", out.getvalue())


def body(state, questions, media):
    files = [medium(shape, i) for i, shape in enumerate(media)]
    return {"state": state, "questions": {name: QUESTIONS[name] for name in questions}} | ({"files": files} if files else {})


def probabilities(answer):
    return [answer["noul"]] if "noul" in answer else list(answer["probabilities"].values())


def answered(server, model, mmproj, requests):
    command = [server, "-m", model, "--mmproj", mmproj, "-np", "1", "-ngl", "0", "-dev", "none", "--no-mmproj-offload",
               "-b", BATCH, "-ub", BATCH, "-c", BATCH, "--port", PORT, "-t", "4", "--no-warmup", "-fa", "off"]
    with open(model.with_suffix(".log"), "w") as log:
        running = subprocess.Popen([str(part) for part in command], stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(PORT, running)
        return [post(PORT, "/v1/systemone", body(*request)) for request in requests]
    except Exception:
        print(model.with_suffix(".log").read_text()[-4000:], file=sys.stderr)
        raise
    finally:
        running.terminate()
        running.wait()


def record(kind, name, args):
    model = kind(FIXTURES / name)
    model.write()
    gguf, mmproj = model.out / "model.gguf", model.out / "mmproj.gguf"
    llama_cpp.convert(args.llama, model.out, model.GGUF_PRE, gguf)
    llama_cpp.convert(args.llama, model.out, model.GGUF_PRE, mmproj, flags=["--mmproj"])
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        wide = [llama_cpp.retype(path, folder / path.name, {"BF16"}, "F32") for path in (gguf, mmproj)]
        answers = answered(args.build / "bin/llama-server", *wide, model.REQUESTS)
    if kind is ClefOmni:
        theirs, answers = answers, published_answers(args.published, model.out, model.REQUESTS)
        for left, right in zip(theirs, answers):
            assert left["usage"]["input_tokens"] == right["usage"]["input_tokens"]
            apart = [abs(a - b) for name, answer in right["answers"].items()
                     for a, b in zip(probabilities(answer), probabilities(left["answers"][name]))]
            print(f"{name}: llama.cpp is within {max(apart):.1e} of the published code")
    cases = []
    for (state, questions, media), reply in zip(model.REQUESTS, answers):
        found = {question: probabilities(reply["answers"][question]) for question in questions}
        for values in found.values():
            values = values if len(values) > 1 else [values[0], 1 - values[0]]
            if max(values) > SUREST or max(values) - 1 / len(values) < UNEVEN or not all(map(math.isfinite, values)):
                print(f"{name}: too sure or too even: {values}")
                return None
        cases.append({"state": state, "questions": {name: QUESTIONS[name] for name in questions}, "media": media,
                      "tokens": reply["usage"]["input_tokens"], "probabilities": found})
    print(name, [case["probabilities"] for case in cases])
    (model.out / "golden.json").write_text(json.dumps({"cases": cases}, indent=1) + "\n")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llama", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--only", choices=MODELS)
    parser.add_argument("--published", type=Path)
    args = parser.parse_args()
    if args.only in (None, "clef_omni") and args.published is None:
        parser.error("clef_omni needs --published")
    for name, kind in MODELS.items():
        if args.only in (None, name):
            for seed in itertools.islice(itertools.count(SEED), 40):
                torch.manual_seed(seed)
                if record(kind, name, args):
                    break
            else:
                sys.exit(f"{name}: no seed shows what it should")


if __name__ == "__main__":
    main()
