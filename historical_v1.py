"""Reproduce the v1.0.0 paper only. Never imported by the live app or worker."""

from __future__ import annotations

import hashlib
import itertools
import json
import secrets
import threading
import zlib
from functools import cache
from pathlib import Path

import numpy as np

import lattice
from inference_service import Model
from live_client import LABELS, SOURCES, encode, unpack
from motion import attention, gelu, linear, softmax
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


def norm(x, w, key):
    center = x - x.mean(-1, keepdims=True)
    y = center / np.sqrt((center * center).mean(-1, keepdims=True) + 1e-5)
    return y * w[key + ".weight"] + w[key + ".bias"]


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


def review(
    destination,
    predict,
    status,
    *,
    source="NAZA",
    weather="simulation",
    cache_path=None,
    now=None,
    coupling=0.85,
    progress=None,
):
    """Paper-only v1 sensitivity calculation. Never deployed."""
    import time
    from datetime import UTC, datetime

    import metar
    from destination import three_worlds, weather_at
    from live_client import LABELS
    from places import resolve

    if source not in SOURCES:
        raise ValueError("Unknown source")
    start = time.perf_counter()
    place = resolve(destination)
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("Time zone required")
    stations, weather_hash, coverage = weather_at(
        place, now, weather, cache_path or metar.CACHE
    )
    plan = lattice.field(place, now, stations, coupling)
    backend = status()
    all_scores = []
    scenes = lattice.scenarios()
    if backend.get("kind") != "replay":
        raise ValueError(
            "This reference calculation is reserved for the historical archive"
        )
    results = (predict(scene) for scene in scenes)
    for n, result in enumerate(results, 1):
        if result["backend"] != backend:
            raise RuntimeError("Model changed. Run the destination again.")
        if result["label"] not in LABELS or result["flags"]:
            raise RuntimeError(
                "A simulated scene was withheld. No destination label issued."
            )
        all_scores.append(
            [result["answers"]["risk"]["scores"][label] for label in LABELS]
        )
        if progress:
            progress(n, len(scenes))
    if status() != backend:
        raise RuntimeError("Model changed. Run the destination again.")
    view = lattice.integrate(plan, all_scores)
    choice = view["nonlocal"]["label"]
    out = {
        "schema": "destination-simulation-v1",
        "source": source,
        "label": choice,
        "simulation_only": True,
        "review_required": True,
        "provenance": "DERIVED",
        "destination": {
            "match": place.name,
            "resolution": place.resolution,
            "geonames_id": place.geo_id,
            "provenance": "IMPORTED",
        },
        "current_location": "UNKNOWN",
        "route": "UNKNOWN",
        "observed_road_risk": "UNKNOWN",
        "query_time_utc": now.astimezone(UTC).isoformat(timespec="seconds"),
        "weather": {
            "mode": weather,
            "status": coverage,
            "stations": stations,
            "snapshot_sha256": weather_hash,
            "provenance": "IMPORTED" if stations else "UNKNOWN",
        },
        "lattice": dict(view, provenance="SIMULATED"),
        "assumptions": "Synthetic approach cells and traffic. Conditions at the destination are unknown.",
        "scenario_count": len(scenes),
        "model_scores_sha256": hashlib.sha256(encode(all_scores)).hexdigest(),
        "control": three_worlds(choice),
        "backend": backend,
    }
    out["receipt_sha256"] = hashlib.sha256(encode(out)).hexdigest()
    out["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return out


def via_client(client, destination, source="NAZA", **options):
    return review(
        destination,
        lambda scene: client.predict(scene, source),
        client.status,
        source=source,
        **options,
    )
