"""Threshold-aware conditional experts, identical NumPy readout for CPU and GPU clients."""

import hashlib
import io
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "routes/v2"
PIN = "16a0cf63c5f5ac2943531c8139e2f0c24514498036d6e54d6cd4e80dbee1ccad"


def bundle():
    data = (ROOT / "threshold.npz").read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("Route v2 checkpoint mismatch")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return dict(z)


def logit(x):
    x = np.clip(x, 1e-5, 1 - 1e-5)
    return np.log(x) - np.log1p(-x)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def estimate(data, params, key="full"):
    """One specialist for each event. All six estimate the same exceedance probability."""
    x = data["x"]
    a = x if key == "plain" else np.concatenate((x, data["q"]), -1)
    get = lambda name: params[key + "_" + name]
    z = np.clip((a - get("xm")) / get("xs"), -6, 6)
    c = np.clip((data["f"] - get("fm")) / get("fs"), -6, 6)
    h = np.tanh(z @ get("a") + get("b"))
    # The final shared function is conditioned on each expert's own window statistics.
    e = np.tanh(h[..., None, :] @ get("c") + c @ get("d") + get("e"))
    residual = (e @ get("g")).squeeze(-1) + get("offset")
    return sigmoid(logit(x[..., 1, None]) + residual)


def softmax(x):
    p = np.exp(x - x.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def votes(probe):
    first, second = [np.asarray(r["logits"], dtype=float) for r in probe["passes"]]
    mask = np.eye(6)[first.argmax(-1)]
    return np.stack((softmax(first), softmax(second - 1e8 * mask)), 1)


def combine(experts, v, gate):
    """Learned reliability coefficients for nomination, challenge and pooled evidence."""
    return (
        np.stack(
            [
                experts.mean(-1),
                (v[:, 0] * experts).sum(-1),
                (v[:, 1] * experts).sum(-1),
            ],
            -1,
        )
        @ gate
    )


def score_all(design, model, probe):
    v = votes(probe)
    rich = estimate(design, model)
    no_wave = estimate(design, model, "plain")
    return {
        "score": combine(rich, v, model["gate"]),
        "no_llama": rich.mean(-1),
        "no_wave_uniform": no_wave.mean(-1),
        "smooth": design["x"][:, 1],
        "mc48": design["x"][:, 0],
        "experts": rich,
    }
