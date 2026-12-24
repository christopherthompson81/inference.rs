#!/usr/bin/env python3
"""Regenerates the rerank fixture of tests/integration/lfm2_bidirectional_tiny.rs: ColBERT's document scores.

Adds the published checkpoint's tokenizer settings and prefixes to the tiny `colbert` checkpoint lfm2_tiny_reference.py
wrote, scores documents with sentence-transformers' `MultiVectorEncoder` (6.0 or newer) in F32, and records how far the
scores move with each rule off. It fails when one is too close to be seen. The repository's own code is run from
`--remote-code <dir>/colbert`; read it first.

With `--published DIR` it scores with the real checkpoint `DIR/colbert` and writes rerank.json beside it for
tests/integration/lfm2_published.rs.

usage: colbert_rerank_reference.py --remote-code DIR
       colbert_rerank_reference.py --published DIR
"""

import argparse
import json
import shutil
import string
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import torch

FIXTURES = Path(__file__).resolve().parent.parent / "crates/inference/tests/fixtures/lfm2_tiny"
OUT = FIXTURES / "colbert_rerank"
CONFIG = "config_sentence_transformers.json"
# of a score, against the 2e-3 the CUDA test allows
VISIBLE = 0.01
QUERY = "Which planet is known as the Red Planet?"
QUERIES = [QUERY, "red", " ".join([QUERY, "Why does it look red from Earth, and since when do we know?"] * 3)]
DOCUMENTS = [
    "Venus is often called Earth's twin because of its similar size and proximity.",
    "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
    "Jupiter, the largest planet in our solar system, has a prominent red spot.",
    "Saturn, famous for its rings, is sometimes mistaken for the Red Planet.",
    "Red.",
]
SETTINGS = {
    "model_type": "ColBERT", "prompts": {"query": "", "document": ""}, "default_prompt_name": None,
    "similarity_fn_name": "MaxSim", "query_prefix": "[Q] ", "document_prefix": "[D] ", "query_length": 32,
    "document_length": 128, "attend_to_expansion_tokens": False, "skiplist_words": list(string.punctuation),
    "do_query_expansion": True,
}
RULES_OFF = {
    "attention hides the expansion": {"attend_to_expansion_tokens": True},
    "queries are expanded": {"do_query_expansion": False},
    "punctuation is skipped": {"skiplist_words": []},
    "the query's prefix": {"query_prefix": "[D] "},
    "the document's prefix": {"document_prefix": "[Q] "},
}


def scores(checkpoint):
    from sentence_transformers import MultiVectorEncoder

    model = MultiVectorEncoder(
        str(checkpoint), trust_remote_code=True, device="cpu", model_kwargs={"dtype": torch.float32})
    # one text at a time, so no document is padded
    documents = [model.encode_document([d]) for d in DOCUMENTS]
    return [[model.similarity(q, d).item() for d in documents] for q in (model.encode_query([q]) for q in QUERIES)]


def write_settings(out):
    tokenizer = json.loads((FIXTURES / "tokenizer.json").read_text())
    config = json.loads((FIXTURES / "tokenizer_config.json").read_text())
    known = len(tokenizer["model"]["vocab"])
    for i, prefix in enumerate((SETTINGS["query_prefix"], SETTINGS["document_prefix"])):
        tokenizer["added_tokens"].append({
            "id": known + i, "content": prefix, "single_word": False, "lstrip": False, "rstrip": False,
            "normalized": True, "special": False})
    bos = config["bos_token"]
    tokenizer["post_processor"] = {
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": bos, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": {bos: {"id": bos, "ids": [tokenizer["model"]["vocab"][bos]], "tokens": [bos]}},
    }
    (out / "tokenizer.json").write_text(json.dumps(tokenizer) + "\n")
    (out / "tokenizer_config.json").write_text(json.dumps(config) + "\n")
    (out / CONFIG).write_text(json.dumps(SETTINGS) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--remote-code", type=Path)
    source.add_argument("--published", type=Path)
    args = parser.parse_args()
    golden = {"queries": QUERIES, "documents": DOCUMENTS}
    if args.published:
        checkpoint = args.published / "colbert"
        golden |= {"scores": scores(checkpoint), "rules": {}}
        (checkpoint / "rerank.json").write_text(json.dumps(golden) + "\n")
        print(golden["scores"])
        return
    OUT.mkdir(exist_ok=True)
    write_settings(OUT)
    with tempfile.TemporaryDirectory() as work:
        checkpoint = Path(work) / "lfm2_colbert"
        shutil.copytree(FIXTURES / "colbert", checkpoint)
        shutil.copytree(OUT, checkpoint, dirs_exist_ok=True)
        for file in (args.remote_code / "colbert").glob("*.py"):
            shutil.copy(file, checkpoint)
        expected = scores(checkpoint)
        rules = {}
        for rule, off in RULES_OFF.items():
            (checkpoint / CONFIG).write_text(json.dumps(SETTINGS | off))
            moved = scores(checkpoint)
            rules[rule] = max(abs(a - b) / abs(b) for r, e in zip(moved, expected) for a, b in zip(r, e))
    (OUT / "golden.json").write_text(json.dumps(golden | {"scores": expected, "rules": rules}) + "\n")
    print(expected, rules)
    sys.exit("\n".join(f"{rule} moves the scores by {by:.3g}" for rule, by in rules.items() if by < VISIBLE) or None)


if __name__ == "__main__":
    main()
