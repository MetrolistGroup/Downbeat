"""Extract beat evidence from the shipped MBM, using BeatWeave 0.10.0 window positions."""

import io
import struct
from pathlib import Path

import numpy as np
import torch

from model import BINS, BeatModel


def read_mbm(path):
    stream = io.BytesIO(Path(path).read_bytes())
    magic, a, b, c, features, width, heads, hidden = struct.unpack("<8i", stream.read(32))
    assert magic == 0x4D424D31
    model = BeatModel(channels=(a, b, c), features=features, width=width, heads=heads, hidden=hidden).eval()

    def read(n, dtype="<f4"):
        return torch.from_numpy(np.frombuffer(stream.read(np.dtype(dtype).itemsize * n), dtype).copy())

    def matrix(w, bias=None):
        rows = len(w)
        w.copy_((read(rows)[:, None] * read(w.numel(), "i1").reshape(rows, -1)).view_as(w))
        if bias is not None:
            bias.copy_(read(rows))

    with torch.no_grad():
        norm = model.input_norm
        norm.eps = 1e-8
        norm.weight.copy_(read(BINS))
        norm.bias.copy_(read(BINS))
        for conv, norm in [model.stem, model.bands1, model.mix1, model.bands2, model.mix2]:
            norm.eps = 1e-8
            matrix(conv.weight, norm.bias)
        for layer in (model.frame, model.down):
            matrix(layer.weight, layer.bias)
        assert struct.unpack("<i", stream.read(4))[0] == len(model.blocks)
        for block in model.blocks:
            block.attention_norm.gain.copy_(read(width))
            block.hidden_norm.gain.copy_(read(width))
            for w in block.query_key_value.weight.chunk(3):
                matrix(w)
            matrix(block.merge.weight)
            for layer in (block.expand, block.contract):
                matrix(layer.weight, layer.bias)
        model.up_norm.gain.copy_(read(width))
        for layer in (model.up, model.smooth, model.combine, model.output):
            matrix(layer.weight, layer.bias)
    assert not stream.read(1)
    return model


def peaks(x):
    ids = np.flatnonzero(
        (x > 0)
        & (x == np.lib.stride_tricks.sliding_window_view(np.pad(x, 3, constant_values=-np.inf), 7).max(1))
    )
    if not len(ids):
        return np.empty(0)
    if np.min(np.diff(ids), initial=2) > 1:
        return ids.astype(float)
    return np.array([group.mean() for group in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)])


def observations(logits):
    beats = peaks(logits[:, 0])
    downs = peaks(logits[:, 1])
    i = np.floor(beats + 0.5).astype(int)
    assigned = np.zeros(len(beats))
    if len(beats) and len(downs):
        assigned[abs(beats[:, None] - downs).argmin(0)] = 1
    window = np.pad(logits[:, 1], 3, constant_values=-100.0)
    db = np.lib.stride_tricks.sliding_window_view(window, 7)[i].max(1)
    return np.stack((beats, logits[i, 0], db, assigned), 1)
