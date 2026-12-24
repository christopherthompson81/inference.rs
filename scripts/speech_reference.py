"""What the speech models' reference scripts share: weights and noise that both sides draw, so none is committed, and
goldens thinned to every so many samples."""

from contextlib import contextmanager

import numpy as np
import torch


def noise(seed, shape, scale):
    """`scale` times uniform noise in [-1, 1): splitmix64 of the seed and each index, by its top 24 bits."""
    with np.errstate(over="ignore"):
        z = np.arange(int(np.prod(shape)), dtype=np.uint64) + (np.uint64(seed) << np.uint64(32))
        z = z * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z ^= z >> np.uint64(31)
    unit = (z >> np.uint64(40)).astype(np.float32) / np.float32(1 << 23) - np.float32(1)
    return torch.from_numpy(unit * np.float32(scale)).reshape(tuple(shape))


def draw(shapes, first_seed):
    """`{name: (shape, scale)}` as the list a fixture keeps and as tensors."""
    listed = [{"name": name, "shape": list(shape), "scale": scale, "seed": first_seed + i}
              for i, (name, (shape, scale)) in enumerate(shapes.items())]
    return listed, {w["name"]: noise(w["seed"], w["shape"], w["scale"]) for w in listed}


def fan_in_scale(shape, gain=1.0):
    """The scale that keeps a layer's output about as large as its input."""
    return round(gain * (3 / max(int(np.prod(shape[1:])), 1)) ** 0.5, 4)


class Draws:
    """Stands in for torch's generators: the n-th call draws from seed `first + n`."""

    def __init__(self, first):
        self.next = first

    def uniform(self, like, **_):
        """`torch.rand_like`."""
        return (self.signed(like) + 1) / 2

    def signed(self, like):
        """Uniform in [-1, 1), standing in for normal draws."""
        self.next += 1
        return noise(self.next - 1, like.shape, 1.0).to(like.device, like.dtype)


@contextmanager
def patched(target, name, value):
    kept = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, kept)


def rounded(samples, stride):
    return [round(x, 7) for x in samples[::stride].tolist()]


def clip(segments, first_seed):
    """Noise at each `[samples, scale]` of `segments` in turn."""
    return torch.cat([noise(first_seed + i, [n], scale) for i, (n, scale) in enumerate(segments)])
