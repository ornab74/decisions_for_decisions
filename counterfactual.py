"""Paired future-branch control, deliberately isolated from training and prediction."""

import hashlib
import json
import sys
from pathlib import Path

import torch

import vision


def assess(folder):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    estimate = vision.load(folder)
    pixels, _ = vision.split_frames()[1]
    # Each history appears with both possible outcomes. No target is present in the input.
    bits = torch.tensor([0, 1]).expand(len(pixels), 2)
    scores = [estimate(p) for p in pixels]
    result = {}
    for key in ("local", "nonlocal"):
        forecast = torch.tensor([s[key] > 0.5 for s in scores]).long()[:, None]
        result[key] = float((forecast == bits).float().mean())
    if any(score != 0.5 for score in result.values()):
        raise ValueError("Hidden future leaked into the ordinary branch")
    assumed = bits.clone()
    corrupted = assumed.clone()
    corrupted[::5] = 1 - corrupted[::5]
    record = {
        "scenario": "fork-2s-v1",
        "input": "SIMULATED",
        "pairs": len(pixels),
        "time_seconds": [-1, 0, 2],
        "pixels_metres": 1,
        "ordinary": {"provenance": "DERIVED", "accuracy": result, "bound": 0.5},
        "fictional": {
            "provenance": "ASSUMED-IMPOSSIBLE",
            "axiom": "retrocausal_query",
            "accuracy": float((assumed == bits).float().mean()),
            "corrupt_every_fifth_pair": float((corrupted == bits).float().mean()),
        },
        "real_evidence": None,
        "vision_sha256": hashlib.sha256(
            (folder / "vision.pt").read_bytes()
        ).hexdigest(),
    }
    return record


if __name__ == "__main__":
    print(json.dumps(assess(Path(sys.argv[1])), indent=2))
