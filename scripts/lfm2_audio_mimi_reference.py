#!/usr/bin/env python3
"""Regenerates tests/fixtures/lfm2_audio_tiny/mimi.json: what the tiny checkpoint says with LFM2-Audio's codec, Mimi, in
place of LFM2.5-Audio's detokenizer.

The two releases differ in that file alone, so the frames are those of speech.json and replies.json
(lfm2_audio_speech_reference.py and lfm2_audio_reply_reference.py), and one longer run of drawn codes, past the
transformer's window. `liquid_audio`'s copy of Kyutai's Mimi, built small, decodes them whole in F32. Its weights are
listed by name, shape and scale, and both sides draw them from `noise`. The file also says how far a set of mistakes moves
the samples; the script fails when one is too close to be seen.

The two scripts run the real checkpoint with `--published`, whichever codec it has.

`liquid_audio` comes from its wheel, unpacked in `--package`. Read it first: it runs as you.

usage: lfm2_audio_mimi_reference.py --package DIR
"""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import torch

from lfm2_audio_speech_reference import CODEBOOKS, CODES, VISIBLE
from lfm2_audio_tiny_reference import FIXTURES, SEED
from speech_reference import draw, fan_in_scale, patched, rounded

WIDTH, FILTERS, FF, LAYERS, CODE_WIDTH = 32, 4, 48, 2, 8
# clear of the seeds of the checkpoint's other drawn weights
FIRST_SEED = 1000
# added to the drawn counts of each code's uses, which are positive
USAGE = 2.0
# the scale of what attention adds, and of the last conv
ATTENTION = 4.0
LAST = 0.005
# past the 125 frames the transformer's window reaches
WINDOW_FRAMES = 125
LONG_FRAMES = 170
LONG_STRIDE = 211
STREAMED = 1e-5


def tiny_mimi():
    from liquid_audio.moshi.models import loaders

    loaders._seanet_kwargs |= {"dimension": WIDTH, "n_filters": FILTERS}
    loaders._quantizer_kwargs |= {"dimension": CODE_WIDTH, "input_dimension": WIDTH, "output_dimension": WIDTH}
    loaders._transformer_kwargs |= {"d_model": WIDTH, "dim_feedforward": FF, "num_layers": LAYERS,
                                    "input_dimension": WIDTH, "output_dimensions": [WIDTH]}
    return loaders.get_mimi(None).eval()


def published_name(name):
    """The package holds an attention's matrices in lists of one and renames the file's as it loads them."""
    return name.replace("in_projs.0.weight", "in_proj_weight").replace("out_projs.0.weight", "out_proj.weight")


def is_read(name):
    """Whether decoding the codebooks LFM2-Audio writes reads the tensor."""
    if name.startswith("quantizer.rvq_rest.vq.layers."):
        return int(name.split(".")[4]) < CODEBOOKS - 1 and "_initialized" not in name
    return (name.startswith(("decoder", "upsample", "quantizer"))
            and not name.endswith(("_initialized", "input_proj.weight")))


def scale(name, shape):
    if name.endswith("embedding_sum"):
        # small beside what the transformer adds
        return 0.2
    if name.endswith("layer_scale_1.scale"):
        return ATTENTION
    if name.endswith((".scale", "cluster_usage")) or ".norm" in name and name.endswith("weight"):
        return 1.0
    if name.endswith("in_proj_weight"):
        # attention that singles steps out, so that one more or less shows
        return 1.0
    if name.startswith("decoder.model.14"):
        # the samples stay within what 16 bits hold
        return LAST
    if name.endswith("bias"):
        return 0.1
    # a transposed conv's sample sums over the inputs, not the outputs
    return fan_in_scale([1, shape[0] if shape[1] > 1 else 1] if ".convtr." in name else shape)


@torch.no_grad()
def decoded(mimi, frames):
    return mimi.decode(torch.tensor(frames).T[None])[0, 0]


@torch.no_grad()
def streamed(mimi, frames):
    """The package's chat demo: a frame at a time. Its ring of keys is one step short of the window, so past the window it
    is not quite what the model card's whole decode says, which is what the file holds."""
    with mimi.streaming(1):
        return torch.cat([mimi.decode(torch.tensor(frame)[None, :, None])[0, 0] for frame in frames])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    sys.path.insert(0, str(parser.parse_args().package))
    import torch.nn.functional as F

    mimi = tiny_mimi()
    held = {published_name(name): list(t.shape) for name, t in mimi.state_dict().items() if is_read(name)}
    shapes = {name: (shape, scale(name, shape)) for name, shape in held.items()}
    listed, tensors = draw(shapes, FIRST_SEED)
    tensors = {name: t + USAGE if name.endswith("cluster_usage") else t for name, t in tensors.items()}
    missing, unexpected = mimi.load_state_dict(tensors, strict=False)
    assert not unexpected and not any(is_read(name) for name in missing)
    speech = json.loads((FIXTURES / "speech.json").read_text())
    replies = json.loads((FIXTURES / "replies.json").read_text())["replies"]
    drawn = torch.randint(0, CODES - 1, (LONG_FRAMES, CODEBOOKS), generator=torch.Generator().manual_seed(SEED))
    long = drawn.tolist()
    samples = decoded(mimi, long)
    largest = samples.abs().max()
    assert largest < 1, largest
    apart = (streamed(mimi, long) - samples).abs() / largest
    within = WINDOW_FRAMES * len(samples) // LONG_FRAMES
    assert apart[:within].max() < STREAMED, apart[:within].max()

    off = lambda moved: ((moved - samples)[::LONG_STRIDE].abs().max() / largest).item()
    layers = mimi.decoder_transformer.transformer.layers
    changed = [frame[:-1] + [frame[-1] ^ 1] for frame in long]
    wrong = {"the last codebook": off(decoded(mimi, changed)),
             "frames that forget those before": off(torch.cat([decoded(mimi, [frame]) for frame in long]))}
    with patched(layers[0].self_attn, "context", 1 << 20), patched(layers[1].self_attn, "context", 1 << 20):
        wrong["attention past the window"] = off(decoded(mimi, long))
    tanh = lambda x: F.gelu(x, approximate="tanh")
    with patched(layers[0], "activation", tanh), patched(layers[1], "activation", tanh):
        near = off(decoded(mimi, long))
    print({k: round(v, 3) for k, v in wrong.items()}, "the tanh GELU", near, "largest", largest.item(), "streamed",
          apart[:within].max().item(), "then", apart.max().item())
    (FIXTURES / "mimi.json").write_text(json.dumps({
        "weights": listed, "usage": USAGE, "speech": rounded(decoded(mimi, speech["frames"]), speech["stride"]),
        "replies": [rounded(decoded(mimi, r["frames"]), r["stride"]) if r["frames"] else [] for r in replies],
        "long": {"frames": long, "stride": LONG_STRIDE, "samples": rounded(samples, LONG_STRIDE)}, "wrong": wrong,
    }) + "\n")
    sys.exit("\n".join(f"{name} moves the speech by {by:.3g}" for name, by in wrong.items() if by < VISIBLE))


if __name__ == "__main__":
    main()
