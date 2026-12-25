#!/usr/bin/env python3
"""Holds the GGUF sweep (tests/integration/gguf_sweep_tiny.rs) to llama.cpp, on the CPU.

The sweep leaves each tiny checkpoint, the GGUF our converter wrote and our logits in a directory. For each model without
a committed GGUF this converts the checkpoint with llama.cpp's convert_hf_to_gguf.py as F32 (and its projector), runs
llama.cpp on both files and prints the largest differences of the log-probabilities. The sweep then reads llama.cpp's files:

  INFERENCE_GGUF_SWEEP_KEEP=/tmp/kept cargo nextest run -p inference --test integration -E 'test(/^gguf_sweep_tiny::/)'
  scripts/gguf_sweep_parity.py /tmp/kept ~/llama.cpp ~/llama.cpp/build
  INFERENCE_GGUF_SWEEP_FILES=/tmp/kept/llama.cpp cargo nextest run ... (the same test)

The tiny tokenizers have no merges and no known hash, so the converter is given a pre-tokenizer's name and a merge.
"""

import argparse
import contextlib
import importlib
import json
import math
import multiprocessing
import struct
import subprocess
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True

import llama_cpp_tiny_reference as llama_cpp

FIXTURES = llama_cpp.ROOT / "crates/inference/tests/fixtures"
PRE_TOKENIZER = "gpt-2"
MERGES_KEY = "tokenizer.ggml.merges"
MERGE = "a b"
DECODE_STEPS = 0
WORKERS = 8
SHOWN_ERROR = 160
# llama.cpp reads the made-up RWKV vocabularies for minutes
PROGRAM_SECONDS = 10


def committed(name):
    fixture = Path(name.replace("small_vlm__", "small_vlm_tiny/")) if "__" in name else Path("published_tiny") / name
    return (FIXTURES / fixture / "model.gguf").exists()


def log_softmax(row):
    top = max(row)
    total = math.log(sum(math.exp(x - top) for x in row))
    return [x - top - total for x in row]


def apart(rows, others):
    if len(rows) != len(others) or len(rows[0]) != len(others[0]):
        return float("nan")
    pairs = ((log_softmax(a), log_softmax(b)) for a, b in zip(rows, others))
    return max(abs(x - y) for a, b in pairs for x, y in zip(a, b))


def with_merge(path, out):
    """The GGUF with a merge if it has a BPE vocabulary without one, which llama.cpp refuses."""
    import gguf

    fields = gguf.GGUFReader(path).fields
    if MERGES_KEY in fields or fields["tokenizer.ggml.model"].contents() != "gpt2":
        return path
    add = gguf.GGUFWriter.write_header_to_file

    def write_header(self, *args, **kwargs):
        self.add_token_merges([MERGE])
        add(self, *args, **kwargs)

    gguf.GGUFWriter.write_header_to_file = write_header
    try:
        return llama_cpp.retype(path, out, (), "F32")
    finally:
        gguf.GGUFWriter.write_header_to_file = add


def scores(program, model, prompt):
    done = subprocess.run([str(x) for x in [program, model, 0, DECODE_STEPS, *prompt]], capture_output=True, text=True,
                          timeout=PROGRAM_SECONDS, check=False)
    if done.returncode:
        raise RuntimeError(f"llama.cpp: {done.stderr.strip()[-SHOWN_ERROR:]}")
    return [[float(x) for x in row.split()] for row in done.stdout.rstrip("\n").split("\n")[1:]]


def convert(llama, checkpoint, out, flags):
    import gguf

    load = gguf.SpecialVocab.__init__

    def with_merges(self, *args, **kwargs):
        load(self, *args, **kwargs)
        self.merges = self.merges or [MERGE]

    gguf.SpecialVocab.__init__ = with_merges
    try:
        llama_cpp.convert(llama, checkpoint, PRE_TOKENIZER, out, "f32", flags)
    finally:
        gguf.SpecialVocab.__init__ = load


def compare(job):
    kept, llama, program = job
    name, out = kept.name, kept.parent / "llama.cpp" / kept.name
    out.mkdir(parents=True, exist_ok=True)
    prompt = json.loads((kept / "prompt.json").read_text())
    raw = (kept / "logits.f32").read_bytes()
    logits = struct.unpack(f"<{len(raw) // 4}f", raw)
    width = len(logits) // len(prompt)
    ours = [logits[i:i + width] for i in range(0, len(logits), width)]
    found = []

    def attempt(what, action):
        try:
            result = action()
            found.append(f"{what} {result:.1e}" if isinstance(result, float) else what)
            return True
        except (Exception, SystemExit) as error:  # noqa: BLE001
            found.append(f"{what}: {str(error).strip() or repr(error)}"[:SHOWN_ERROR + 40])
            traceback.print_exc()
            return False

    with open(out / "log.txt", "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        mine = kept / "gguf/model.gguf"
        if mine.exists():
            attempt("ours in llama.cpp", lambda: apart(ours, scores(program, with_merge(mine, out / "ours.gguf"), prompt)))
        theirs = out / "model.gguf"
        if attempt("converted", lambda: convert(llama, kept / "hf", theirs, [])):
            attempt("theirs in llama.cpp", lambda: apart(ours, scores(program, theirs, prompt)))
        if any((kept / "hf" / file).exists() for file in ["preprocessor_config.json", "processor_config.json"]):
            attempt("projector", lambda: convert(llama, kept / "hf", out / "mmproj.gguf", ["--mmproj"]))
    return f"{name}: {', '.join(found)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kept", type=Path)
    parser.add_argument("llama_cpp", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--only", help="models whose name has this in it")
    args = parser.parse_args()
    llama = args.llama_cpp.resolve()
    sys.path[:0] = [str(llama), str(llama / "gguf-py")]
    program = llama_cpp.compile_logits(llama, args.build.resolve() / "bin", args.kept / "llama_cpp_logits")
    kept = sorted(path.parent for path in args.kept.glob("*/prompt.json"))
    kept = [path for path in kept if not committed(path.name) and (args.only or "") in path.name]
    # a process each, as the converter keeps state in its classes; the slow imports are made once, before they fork
    importlib.import_module("convert_hf_to_gguf")
    importlib.import_module("transformers")
    with multiprocessing.get_context("fork").Pool(WORKERS, maxtasksperchild=1) as pool:
        for line in pool.imap(compare, [(path, llama, program) for path in kept]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
