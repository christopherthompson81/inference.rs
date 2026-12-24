#!/usr/bin/env python3
"""Regenerates the fixtures of tests/integration/t5_tiny.rs.

For T5 v1.0, FLAN-T5, mT5 and UMT5 this writes a tiny random checkpoint with the published config fields, tensor names
and dtypes, runs transformers on it for prompts of several lengths and the cached greedy steps after each, and converts
it with llama.cpp's convert_hf_to_gguf.py. The encoder alone is written as sentence-transformers publishes one
(pooling, projection, normalization) and its embeddings are recorded. All of them share a small SentencePiece file, the
only tokenizer the mT5 and T5 v1.1 checkpoints have.

transformers 5.19 scales UMT5's decoder output by d_model ** -0.5 as for a tied head, whatever the config says. The
published UMT5 checkpoints have a head of their own, and neither transformers 4 nor llama.cpp does it, so the script turns it off.

usage: t5_tiny_reference.py <llama.cpp checkout>
"""

import argparse
import io
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from safetensors.torch import save_file

import llama_cpp_tiny_reference as llama_cpp

FIXTURES = llama_cpp.ROOT / "crates/inference/tests/fixtures/t5_tiny"
SEED = 20261224
VOCAB = 128
PIECES = 100
HIDDEN, HEADS, D_KV, FF = 32, 4, 12, 48
# llama.cpp's converter names no decoder block past the encoder's depth
ENCODER_LAYERS, DECODER_LAYERS = 3, 2
BUCKETS = 32
# the second starts shorter and generates its way to the first's length; the last passes the farthest bucket's 128
PROMPT_LENS = [24, 17, 24, 150]
STEPS = 14
EMBEDDING = 20
# "The" has pieces the vocabulary lacks; llama.cpp's converter leaves the names of the extra ids out
TEXT = "The  small house stands\non a hill. "
SENTINEL_TEXT = "a small<extra_id_0> stands near <extra_id_1>"
TEXTS = ["a small red house", "rain falls on the hill and on the river"]

IDS = {"decoder_start_token_id": 0, "eos_token_id": 1, "pad_token_id": 0, "vocab_size": VOCAB}
SIZES = {"d_model": HIDDEN, "d_ff": FF, "d_kv": D_KV, "num_heads": HEADS, "num_layers": ENCODER_LAYERS,
         "relative_attention_num_buckets": BUCKETS, "layer_norm_epsilon": 1e-06, "dropout_rate": 0.1,
         "initializer_factor": 1.0, "is_encoder_decoder": True}
GATED = SIZES | IDS | {"feed_forward_proj": "gated-gelu", "num_decoder_layers": DECODER_LAYERS,
                       "tie_word_embeddings": False}
# t5-small's names neither its activation, its decoder's depth nor its tied head
CASES = {
    "t5": SIZES | IDS | {"architectures": ["T5ForConditionalGeneration"], "model_type": "t5", "n_positions": 512,
                         "output_past": True},
    "flan": GATED | {"architectures": ["T5ForConditionalGeneration"], "model_type": "t5", "n_positions": 512,
                     "relative_attention_max_distance": 128},
    "mt5": GATED | {"architectures": ["MT5ForConditionalGeneration"], "model_type": "mt5",
                    "tokenizer_class": "T5Tokenizer"},
    # published without a model_type
    "umt5": GATED | {"architectures": ["UMT5ForConditionalGeneration"], "dense_act_fn": "gelu_new",
                     "is_gated_act": True, "relative_attention_max_distance": 128, "scalable_attention": True,
                     "tokenizer_class": "T5Tokenizer"},
}
WORDS = "the a small large red old house hill river rain falls stands on and in of to by with near under light".split()


def rand(*shape, std=0.2):
    return torch.randn(*shape) * std


def attention(name):
    inner = HEADS * D_KV
    return {f"{name}.{p}.weight": rand(inner, HIDDEN) for p in "qkv"} | {f"{name}.o.weight": rand(HIDDEN, inner)}


def stack(name, layers, decoder, gated, every_layer_bias):
    tensors = {f"{name}.final_layer_norm.weight": 1 + 0.2 * torch.randn(HIDDEN)}
    for n in range(layers):
        block = f"{name}.block.{n}.layer"
        tensors |= attention(f"{block}.0.SelfAttention")
        if n == 0 or every_layer_bias:
            tensors[f"{block}.0.SelfAttention.relative_attention_bias.weight"] = torch.randn(BUCKETS, HEADS)
        if decoder:
            tensors |= attention(f"{block}.1.EncDecAttention")
        last = f"{block}.{2 if decoder else 1}"
        for wi in ["wi_0", "wi_1"] if gated else ["wi"]:
            tensors[f"{last}.DenseReluDense.{wi}.weight"] = rand(FF, HIDDEN)
        tensors[f"{last}.DenseReluDense.wo.weight"] = rand(HIDDEN, FF)
        for i in range(3 if decoder else 2):
            tensors[f"{block}.{i}.layer_norm.weight"] = 1 + 0.2 * torch.randn(HIDDEN)
    return tensors


def weights(name, config):
    gated = "feed_forward_proj" in config
    umt5 = name == "umt5"
    # a tied head favors the token it was fed, more so the larger the embedding
    tensors = {"shared.weight": rand(VOCAB, HIDDEN, std=1.0 if gated else 0.3)}
    tensors |= stack("encoder", ENCODER_LAYERS, False, gated, umt5)
    # T5 v1.0's decoder is as deep as its encoder
    tensors |= stack("decoder", config.get("num_decoder_layers", ENCODER_LAYERS), True, gated, umt5)
    if name in ["mt5", "umt5"]:
        for side in ["encoder", "decoder"]:
            tensors[f"{side}.embed_tokens.weight"] = tensors["shared.weight"].clone()
    if not config.get("tie_word_embeddings", True):
        tensors["lm_head.weight"] = rand(VOCAB, HIDDEN)
    return tensors


def write_tokenizer(out):
    import sentencepiece

    words = random.Random(SEED)
    lines = [" ".join(words.choices(WORDS, k=9)) + "." for _ in range(400)]
    model = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(lines), model_writer=model, vocab_size=PIECES, model_type="unigram", pad_id=0, eos_id=1,
        unk_id=2, bos_id=-1, hard_vocab_limit=False, num_threads=1, minloglevel=2)
    (out / "spiece.model").write_bytes(model.getvalue())
    pieces = sentencepiece.SentencePieceProcessor(model_proto=model.getvalue()).vocab_size()
    (out / "tokenizer_config.json").write_text(json.dumps(
        {"eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>", "extra_ids": VOCAB - pieces}) + "\n")


def copy_tokenizer(out):
    for file in ["spiece.model", "tokenizer_config.json"]:
        shutil.copy(FIXTURES / file, out / file)


def load(name, checkpoint, config):
    import transformers

    # AutoConfig cannot place the UMT5 config, which names no model type
    model_class = getattr(transformers, config["architectures"][0])
    model, info = model_class.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    missing = {k: v for k, v in info.items() if v}
    assert not missing, missing
    if name == "umt5":
        model.config.tie_word_embeddings = False
    return model.eval()


def greedy(model, prompt):
    encoded = model.get_encoder()(input_ids=torch.tensor([prompt]))
    ids, cache, tokens, rows = torch.tensor([[0]]), None, [], []
    for _ in range(STEPS):
        out = model(encoder_outputs=encoded, decoder_input_ids=ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        rows.append([round(x, 6) for x in out.logits[0, -1].tolist()])
        tokens.append(int(out.logits[0, -1].argmax()))
        ids = torch.tensor([[tokens[-1]]])
    return {"prompt": prompt, "tokens": tokens, "logits": rows}


def round_to_q8_0(weight):
    """`weight` as Q8_0 holds it: 32 values a block, over a scale kept in f16."""
    blocks = weight.reshape(-1, 32)
    scale = blocks.abs().amax(1, keepdim=True) / 127
    return (torch.round(blocks / scale) * scale.half().float()).reshape(weight.shape)


def generation_case(name, config, llama, work):
    torch.manual_seed(SEED + list(CASES).index(name))
    checkpoint = work / name
    checkpoint.mkdir()
    copy_tokenizer(checkpoint)
    (checkpoint / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    save_file(weights(name, config), checkpoint / "model.safetensors", metadata={"format": "pt"})
    model = load(name, checkpoint, config)
    tokenizer = t5_tokenizer(checkpoint)
    prompts = [torch.randint(3, VOCAB, (n,)).tolist() for n in PROMPT_LENS]
    golden = {"cases": [greedy(model, prompt) for prompt in prompts], "texts": []}
    for text in [TEXT, SENTINEL_TEXT]:
        ids = tokenizer(text).input_ids
        golden["texts"].append({"text": text, "ids": ids, "tokens": greedy(model, ids)["tokens"]})
    if name == "flan":
        for part in model.modules():
            # a row that is no whole number of blocks stays as it is
            if isinstance(part, torch.nn.Linear) and part.weight.shape[1] % 32 == 0:
                part.weight.data = round_to_q8_0(part.weight.data)
        model.shared.weight.data = round_to_q8_0(model.shared.weight.data)
        golden["q8_0"] = [greedy(model, prompt) for prompt in prompts]
    out = FIXTURES / name
    out.mkdir(exist_ok=True)
    for file in ["config.json", "model.safetensors"]:
        shutil.copy(checkpoint / file, out / file)
    (out / "logits.json").write_text(json.dumps(golden) + "\n")
    # mT5's file has the same tensors as FLAN-T5's
    if name != "mt5":
        llama_cpp.convert(llama, checkpoint, "default", out / "model.gguf", "f32")
    print(name, [case["tokens"] for case in golden["cases"]], [text["ids"] for text in golden["texts"]])


def t5_tokenizer(checkpoint):
    from transformers import T5Tokenizer

    return T5Tokenizer.from_pretrained(checkpoint)


def encoder_case(work):
    """The layout of sentence-transformers/sentence-t5-base."""
    from transformers import T5EncoderModel

    torch.manual_seed(SEED)
    out = FIXTURES / "encoder"
    out.mkdir(exist_ok=True)
    config = SIZES | IDS | {"architectures": ["T5EncoderModel"], "model_type": "t5", "n_positions": 512,
                            "feed_forward_proj": "relu"}
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    tensors = {"shared.weight": torch.randn(VOCAB, HIDDEN)} | stack("encoder", ENCODER_LAYERS, False, False, False)
    save_file({k: v.half() for k, v in tensors.items()}, out / "model.safetensors", metadata={"format": "pt"})
    modules = [("0", "", "sentence_transformers.models.Transformer"), ("1", "1_Pooling", "sentence_transformers.models.Pooling"),
               ("2", "2_Dense", "sentence_transformers.models.Dense"),
               ("3", "3_Normalize", "sentence_transformers.models.Normalize")]
    (out / "modules.json").write_text(json.dumps(
        [{"idx": int(n), "name": n, "path": path, "type": kind} for n, path, kind in modules], indent=1) + "\n")
    for directory in ["1_Pooling", "2_Dense"]:
        (out / directory).mkdir(exist_ok=True)
    (out / "1_Pooling/config.json").write_text(json.dumps(
        {"word_embedding_dimension": HIDDEN, "pooling_mode_cls_token": False, "pooling_mode_mean_tokens": True,
         "pooling_mode_max_tokens": False, "pooling_mode_mean_sqrt_len_tokens": False}) + "\n")
    (out / "2_Dense/config.json").write_text(json.dumps(
        {"in_features": HIDDEN, "out_features": EMBEDDING, "bias": False,
         "activation_function": "torch.nn.modules.linear.Identity"}) + "\n")
    dense = rand(EMBEDDING, HIDDEN).half()
    save_file({"linear.weight": dense}, out / "2_Dense/model.safetensors", metadata={"format": "pt"})

    checkpoint = work / "encoder"
    shutil.copytree(out, checkpoint)
    copy_tokenizer(checkpoint)
    model = T5EncoderModel.from_pretrained(checkpoint, dtype=torch.float32).eval()
    tokenizer = t5_tokenizer(checkpoint)
    embeddings = []
    for text in TEXTS:
        hidden = model(input_ids=torch.tensor([tokenizer(text).input_ids])).last_hidden_state[0]
        projected = dense.float() @ hidden.mean(0)
        embeddings.append([round(x, 7) for x in (projected / projected.norm()).tolist()])
    (out / "embeddings.json").write_text(json.dumps({"texts": TEXTS, "embeddings": embeddings}) + "\n")
    print("encoder", [e[:3] for e in embeddings])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("llama_cpp", type=Path)
    llama = parser.parse_args().llama_cpp.resolve()
    FIXTURES.mkdir(parents=True, exist_ok=True)
    write_tokenizer(FIXTURES)
    with tempfile.TemporaryDirectory() as work, torch.no_grad():
        for name, config in CASES.items():
            generation_case(name, config, llama, Path(work))
        encoder_case(Path(work))


if __name__ == "__main__":
    main()
