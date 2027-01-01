"""CPU-only desktop runtime for the frozen Seattle release.

The fixed destination grid uses the exact released H200 conditional score
table. General scenes use the trained CPU attention head and raster frames
use both original vision networks. All three paths run without PyTorch.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import secrets
import threading
import zlib
from functools import cache
from pathlib import Path

import numpy as np

import lattice
from inference_service import Model
from live_client import LABELS, SOURCES, encode, unpack
from scene_policy import normalize, unsupported
from screen import canonical
from simulate import QUESTIONS
from weights import BUNDLES, FILES, verify_file

ROOT = Path(__file__).resolve().parent
H, W = 12, 16


@cache
def data():
    for name in BUNDLES["portable"]:
        verify_file(name, ROOT / name)
    with np.load(ROOT / "portable/weights.npz", allow_pickle=False) as buf:
        tensors = dict(buf)
    if not all(np.isfinite(a).all() for a in tensors.values()):
        raise ValueError("Invalid portable weights")
    spec = json.loads((ROOT / "cpu/report.json").read_bytes())
    replay = json.loads((ROOT / "results/seattle.json").read_bytes())
    capsule = replay["model"]
    if (
        capsule["templates_sha256"]
        != hashlib.sha256(encode(lattice.scenarios())).hexdigest()
        or capsule["checkpoint_sha256"] != FILES["h200/model.pt"][1]
        or capsule["base_sha256"] != FILES["llama.bin"][1]
        or capsule["flow_sha256"] != FILES["flow/weights.npz"][1]
        or spec["sha256"] != FILES["cpu/model.pt"][1]
    ):
        raise ValueError("Portable model mismatch")
    return tensors, spec, replay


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


def norm(x, w, key):
    center = x - x.mean(-1, keepdims=True)
    y = center / np.sqrt((center * center).mean(-1, keepdims=True) + 1e-5)
    return y * w[key + ".weight"] + w[key + ".bias"]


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


def scene_prediction(scene):
    w, report, _ = data()
    text = normalize(scene)
    if len(text.split(". ")) != 5:
        raise ValueError("Five distinct fields required")
    words = canonical(text).split()
    vocab = set(report["vocabulary"])
    novelty = sum(word not in vocab for word in words) / max(1, len(words))
    tokens = words + [" ".join(p) for p in itertools.pairwise(words)]
    cols = sorted({zlib.crc32(t.encode()) % 2048 for t in tokens})
    z = (
        gelu(w["embed.0.weight"][:, cols].sum(1) + w["embed.0.bias"]).reshape(3, 64)
        + w["bias"]
    )
    h = norm(z, w, "norm")
    merged = norm(z + attention(h, w), w, "project.0")
    logits = linear(gelu(linear(merged, w, "project.1")), w, "project.3")
    temp = np.array(report["temperature"][int(novelty > 0.15)], np.float32)
    scores = softmax(np.log(np.maximum(softmax(logits), 1e-9)) / temp[:, None])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite model output")
    levels = scores.argmax(-1)
    reasons = unsupported(scene)
    # Mirror road.load's float32 tensor.item() comparison for review flags.
    # Temperature selection above uses a tensor-to-tensor threshold instead.
    if float(np.float32(novelty)) > 0.15:
        reasons.append("unfamiliar wording")
    if scores.max(-1).min() < 0.70:
        reasons.append("uncertain choice")
    if levels[0] < max(levels[1:]):
        reasons.append("inconsistent factors")
    answers = {
        name: {
            "choice": LABELS[ix],
            "scores": dict(zip(LABELS, p.tolist(), strict=True)),
            "weights": {"lexical": 1.0},
        }
        for name, ix, p in zip(QUESTIONS, levels, scores, strict=True)
    }
    return {
        "label": None if reasons else LABELS[levels[0]],
        "action": "[action]review[/action]" if reasons else "[action]lexical[/action]",
        "answers": answers,
        "flags": reasons,
        "input": "IMPORTED",
        "output": "DERIVED",
        "review_required": True,
        "training": "SIMULATED",
    }


class FrozenScenarios:
    """Only exact members of the simulation grid are eligible for table lookup."""

    def __init__(self):
        replay = data()[2]["model"]
        rows = replay["predictions"]["risk"]
        self.scores = {
            encode(s): r for s, r in zip(lattice.scenarios(), rows, strict=True)
        }
        if len(self.scores) != 28:
            raise ValueError("Incomplete scenario table")
        self.info = {
            "kind": "replay",
            "ready": True,
            "training": "SIMULATED",
            "device": "CPU / H200 score replay",
            "sha256": replay["checkpoint_sha256"],
            "base_sha256": replay["base_sha256"],
            "table_sha256": FILES["results/seattle.json"][1],
        }

    def status(self):
        return dict(self.info)

    def predict(self, scene, source="NAZA"):
        if source not in SOURCES or encode(scene) not in self.scores:
            raise ValueError("This table covers only the 28 frozen simulated scenes")
        p = self.scores[encode(scene)]
        return {
            "label": LABELS[int(np.argmax(p))],
            "flags": [],
            "backend": self.status(),
            "review_required": True,
            "answers": {"risk": {"scores": dict(zip(LABELS, p, strict=True))}},
        }

    classify = predict


class PortableModel(Model):
    """Shares request limits, abstention and error handling with the signed service."""

    def __init__(self):
        self.predict = scene_prediction
        self.gate = threading.BoundedSemaphore(1)
        self.scenario_model = FrozenScenarios()
        self.info = {
            "kind": "cpu",
            "ready": True,
            "device": "CPU",
            "training": "SIMULATED",
            "sha256": FILES["cpu/model.pt"][1],
            "base_sha256": None,
            "portable_sha256": FILES["portable/weights.npz"][1],
            "instance": secrets.token_hex(6),
        }


class OfflineClient:
    def __init__(self):
        self.engine = PortableModel()
        self.scenario_client = self.engine.scenario_model
        self.spatial_engine = True

    def status(self):
        return self.engine.status()

    def predict(self, payload, source=None):
        detected, scene = unpack(payload)
        source = source or detected
        if source not in SOURCES:
            raise ValueError("Invalid source")
        return dict(
            self.engine.classify(scene),
            source=source,
            schema="qrs-risk-v1",
            model="cpu",
        )


def trajectories():
    w = data()[0]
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
    params = data()[0]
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
