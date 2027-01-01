"""NumPy-only inference for the simulated queue ensemble."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "flow" / "weights.npz"
DIGEST = "72c80cb9522ed82ed1a7e973640ae8ee9eefdac1d17af2807db18d616fcc444d"
STRESS = np.array([0.0, 0.35, 0.41, 0.58, 0.94, 0.85, 0.91], dtype=np.float32)
SHAPES = {
    "w1": (5, 6, 48),
    "b1": (5, 1, 48),
    "w2": (5, 48, 32),
    "b2": (5, 1, 32),
    "w3": (5, 32, 4),
    "b3": (5, 1, 4),
    "temp": (1,),
}


def heuristic(x):
    city, peak, _, r, damp, _ = np.asarray(x, dtype=float).T
    fast = 0.10 + 0.32 * r + 0.08 * (1 - city)
    incident = 0.012 + 0.032 * damp + 0.012 * peak
    crowd = (
        (1 - fast - incident)
        * (0.045 + 0.19 * city + 0.50 * peak + 0.09 * damp)
        * (1 - 0.38 * r)
    )
    return np.c_[1 - fast - incident - crowd, crowd, fast, incident]


def validate(params):
    if params.keys() != SHAPES.keys() or any(
        params[k].shape != shape or not np.isfinite(params[k]).all()
        for k, shape in SHAPES.items()
    ):
        raise ValueError("Unexpected or nonfinite flow parameters")
    if not 0.5 <= params["temp"].item() <= 2:
        raise ValueError("Invalid calibration")
    return params


@lru_cache(maxsize=1)
def load(path=CHECKPOINT):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Flow checkpoint SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            return validate(dict(data))


def probability(x, params=None):
    x = np.asarray(x, dtype=np.float32)
    if (
        x.ndim != 2
        or x.shape[1] != 6
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x > 1).any()
    ):
        raise ValueError("Invalid queue predictors")
    p = load() if params is None else params
    h = np.tanh((2 * x - 1) @ p["w1"] + p["b1"])
    h = np.tanh(h @ p["w2"] + p["b2"])
    logits = (h @ p["w3"] + p["b3"]) / p["temp"]
    proba = np.exp(logits - logits.max(2, keepdims=True))
    return proba / proba.sum(2, keepdims=True)


def conditional(city, peak, night, radii, mass):
    """P(approach class | cell, weather, time, synthetic flow)."""
    pressure = np.sqrt(mass / mass.max())
    x = [
        [city, peak, night, r, stress, p]
        for r, p in zip(radii, pressure, strict=True)
        for stress in STRESS
    ]
    return probability(x).reshape(5, len(mass), len(STRESS), 4)
