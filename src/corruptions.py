"""Four corruptions on [0,1] image tensors (decisions 10, 11).

Each function takes x of shape (3, H, W) or (N, 3, H, W) with values in [0,1]
and returns a tensor of the same shape, still in [0,1].
"""
import math
import zlib

import numpy as np
import torch
from torchvision.transforms.v2 import functional as F

NAMES = ["blur", "darkness", "noise", "occlusion"]


def round_to_8bit(x):
    """Snap to the 256 levels a real camera image has (decision 11)."""
    return torch.round(x.clamp(0, 1) * 255) / 255


def blur(x, sigma, generator=None):
    kernel = 2 * math.ceil(3 * sigma) + 1
    return F.gaussian_blur(x, kernel_size=[kernel, kernel], sigma=[sigma, sigma])


def darkness(x, multiplier, generator=None):
    return x * multiplier


def noise(x, std, generator=None):
    n = torch.randn(x.shape, generator=generator) * std
    return (x + n).clamp(0, 1)


def occlusion(x, area, generator=None):
    """Gray (0.5) square covering `area` of the image, at a random position."""
    h, w = x.shape[-2:]
    side = round(math.sqrt(area * h * w))
    top = torch.randint(0, h - side + 1, (1,), generator=generator).item()
    left = torch.randint(0, w - side + 1, (1,), generator=generator).item()
    x = x.clone()
    x[..., top:top + side, left:left + side] = 0.5
    return x


FUNCS = {"blur": blur, "darkness": darkness, "noise": noise, "occlusion": occlusion}


def apply(x, name, value, generator=None):
    return FUNCS[name](x, value, generator=generator)


# ---------------------------------------------------------------- evaluation

def image_seed(name, severity, index):
    """Stable seed from (corruption, severity, image index). Python's hash() is
    randomized per process, so use crc32 instead."""
    return zlib.crc32(f"{name}|{severity}|{index}".encode())


def corrupt_set(images_chw_uint8, name, severity, severity_table):
    """Corrupt a whole evaluation set (decision 21).

    Every image gets its own generator seeded from (name, severity, index), so the
    result is identical every time and for every model. Returns uint8 (N,3,H,W).
    """
    value = severity_table[name][severity - 1]
    out = torch.empty_like(images_chw_uint8)
    chunk = 1024  # bounded memory: a full-set blur at once was killed on an 8 GB laptop
    for start in range(0, len(images_chw_uint8), chunk):
        x = images_chw_uint8[start:start + chunk].float() / 255.0
        if name in ("blur", "darkness"):  # deterministic: no generator needed
            y = apply(x, name, value)
        else:
            y = torch.empty_like(x)
            for j in range(len(x)):
                g = torch.Generator().manual_seed(image_seed(name, severity, start + j))
                y[j] = apply(x[j], name, value, generator=g)
        out[start:start + chunk] = (round_to_8bit(y) * 255).round().to(torch.uint8)
    return out


# ---------------------------------------------------------------- training

def training_ranges(severity_table, max_severity=5):
    """(low, high) parameter range covering severities 1..max_severity for each corruption."""
    return {name: (min(vals[:max_severity]), max(vals[:max_severity]))
            for name, vals in severity_table.items()}


def random_training_corruption(x, names, ranges):
    """Decisions 13, 22: pick one of the targeted corruptions, at a strength drawn
    uniformly from the continuous range spanned by severities 1..5."""
    name = names[torch.randint(len(names), (1,)).item()]
    low, high = ranges[name]
    value = low + (high - low) * torch.rand(1).item()
    return apply(x, name, value)
