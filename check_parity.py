"""Compare the portable runtime against the saved PyTorch models on CPU.

No training, cloud credentials, base download or GPU required. Run from source.
"""

import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch

import historical_v1 as local_engine
import lattice
import motion
import road
import vision
from live_client import LABELS
from simulate import QUESTIONS, SPLITS
from smoke_live import cases
from weights import verify_file

ROOT = Path(__file__).resolve().parent
FIELDS = ("road_type", "weather", "traffic", "obstacles", "sensor_notes")
TOLERANCE = 1e-5


def scenes():
    """Reconstruct the five named fields without consulting the simulated labels."""
    archive = ROOT / "results/approved.zip"
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        if manifest["sha256"] != road.DATA_SHA:
            raise ValueError("Unexpected simulation manifest")
        for split in SPLITS:
            rows = z.read(split + ".jsonl").splitlines()
            if len(rows) != manifest["counts"][split]:
                raise ValueError("Unexpected simulation size")
            for line in rows:
                fields = json.loads(line)["observation"].split(". ")
                yield split, dict(zip(FIELDS, fields, strict=True))
    for s in lattice.scenarios():
        yield "grid", s
    for s, _ in cases():
        yield "integration", s


def compare():
    torch.set_num_threads(1)
    for name in ("cpu/model.pt", "h200/vision.pt"):
        verify_file(name, ROOT / name)
    reference = road.load(ROOT / "cpu")
    app = local_engine.OfflineClient()
    counts = {}
    error = 0.0
    withheld = 0
    for split, scene in scenes():
        a = reference(scene)
        b = app.predict(scene)
        counts[split] = counts.get(split, 0) + 1
        if any(a[k] != b[k] for k in ("label", "flags", "action", "review_required")):
            raise AssertionError(
                f"Decision or review mismatch in {split} row {counts[split]}"
            )
        withheld += int(a["label"] is None)
        for q in QUESTIONS:
            x, y = a["answers"][q], b["answers"][q]
            if x["choice"] != y["choice"]:
                raise AssertionError(
                    f"Choice mismatch in {split} row {counts[split]} ({q})"
                )
            for label in LABELS:
                d = abs(x["scores"][label] - y["scores"][label])
                if not d <= TOLERANCE:
                    raise AssertionError(
                        f"Score mismatch in {split} row {counts[split]} ({q})"
                    )
                error = max(error, d)
    predict = vision.load(ROOT / "h200")
    frames, targets = motion.trajectories()
    original_frames, original_labels = vision.split_frames()[1]
    np.testing.assert_array_equal(frames, original_frames.numpy())
    np.testing.assert_array_equal(targets, original_labels.numpy())
    raster_error = 0.0
    for i, frame in enumerate(frames):
        scores = predict(torch.tensor(frame))
        alt = motion.raster(frame)
        for name in ("local", "nonlocal"):
            diff = abs(scores[name] - alt[name])
            if not diff <= TOLERANCE or (scores[name] > 0.5) != (alt[name] > 0.5):
                raise AssertionError(f"Motion mismatch in pair {i} ({name})")
            raster_error = max(raster_error, diff)
    return {
        "device": "CPU",
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "approved_zip_sha256": hashlib.sha256(
            (ROOT / "results/approved.zip").read_bytes()
        ).hexdigest(),
        "tolerance": TOLERANCE,
        "scene": {
            "counts": counts,
            "total": sum(counts.values()),
            "withheld": withheld,
            "matched_choices_actions_and_flags": True,
            "probabilities": sum(counts.values()) * len(QUESTIONS) * len(LABELS),
            "max_absolute_error": error,
        },
        "motion": {
            "frame_pairs": len(frames),
            "matched_classes": True,
            "probabilities": 2 * len(frames),
            "max_absolute_error": raster_error,
        },
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
