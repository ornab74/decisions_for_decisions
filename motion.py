"""Standalone two-frame occupancy experiment. Never produces a road band."""

import math
from functools import cache
from pathlib import Path

import numpy as np

from weights import verify_file

H, W = 12, 16


@cache
def data():
    path = Path(__file__).resolve().parent / "portable/vision.npz"
    verify_file("portable/vision.npz", path)
    with np.load(path, allow_pickle=False) as buf:
        return dict(buf)


def softmax(x):
    p = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def gelu(x):
    # Exact erf form. The built-in math implementation avoids a SciPy dependency.
    a = np.asarray(x, dtype=np.float32)
    c = math.sqrt(0.5)
    erf = np.fromiter(
        (math.erf(float(v) * c) for v in a.flat), dtype=np.float32, count=a.size
    )
    return a * 0.5 * (1 + erf.reshape(a.shape))


def linear(x, w, key):
    return x @ w[key + ".weight"].T + w[key + ".bias"]


def attention(x, w, query=None):
    q, k, v = np.split(
        x @ w["cross.in_proj_weight"].T + w["cross.in_proj_bias"], 3, axis=-1
    )
    if query is not None:
        q = q[query : query + 1]
    q, k, v = [a.reshape(len(a), 4, -1).transpose(1, 0, 2) for a in (q, k, v)]
    weights = softmax((q @ k.transpose(0, 2, 1)) / math.sqrt(k.shape[-1]))
    out = (weights @ v).transpose(1, 0, 2).reshape(len(q[0]), -1)
    return linear(out, w, "cross.out_proj")


def trajectories():
    w = data()
    frames = np.eye(H * W, dtype=np.float32)[w["frames"]].reshape(-1, 2, H, W)
    return frames, w["labels"]


def raster(frame):
    if (
        frame.shape != (2, H, W)
        or not ((frame == 0) | (frame == 1)).all()
        or (frame.sum((1, 2)) != 1).any()
    ):
        raise ValueError("Expected one occupied cell per frame")
    a, b = map(int, frame.reshape(2, -1).argmax(1))
    if abs(a // W - b // W) > 1 or abs(a % W - b % W) > 2:
        raise ValueError("Outside simulated motion limits")
    params = data()
    scores = {}
    for k in ("local", "nonlocal"):
        w = {
            name.split("/", 1)[1]: v
            for name, v in params.items()
            if name.startswith(k + "/")
        }
        x = np.concatenate([frame, w["grid"]]).astype(np.float32).transpose(1, 2, 0)
        h = gelu(x @ w["encode.0.weight"][:, :, 0, 0].T + w["encode.0.bias"])
        p = np.pad(h, ((1, 1), (1, 1), (0, 0)))
        tiles = np.lib.stride_tricks.sliding_window_view(p, (3, 3), axis=(0, 1))
        tokens = gelu(
            tiles.reshape(H * W, -1) @ w["encode.2.weight"].reshape(32, -1).T
            + w["encode.2.bias"]
        )
        s = tokens[b]
        if k == "nonlocal":
            s = s + attention(tokens, w, b)[0]
        scores[k] = float(
            softmax(linear(gelu(linear(s, w, "decode.0")), w, "decode.2"))[1]
        )
    return scores
