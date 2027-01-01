"""Fit a regularized 4096-to-3 projection on frozen spatial Llama activations."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import grid_training as lab
import grid_spec as spec
from weights import FILES

MANIFEST = "043dd439a64c4120ce758ce0cae9312036baa9b479e2d60ab5180c5a6feb36bc"
PENALTIES = (0.01, 0.001, 0.0001, 0.00001)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def weighted_ce(z, target):
    # Each city contributes equally. Its central readout, used by the app,
    # and the mean across all 81 predictions each receive half the weight.
    loss = -(target * z.log_softmax(-1)).sum(-1)
    return 0.5 * (loss[:, spec.CENTER].mean() + loss.mean())


def learn(x, y, penalty):
    mean = x.mean((0, 1))
    scale = (x - mean).square().sum(-1).mean().sqrt().clamp_min(0.0001)
    a = (x - mean) / scale
    w = torch.zeros(3, a.size(-1), requires_grad=True)
    b = y.mean((0, 1)).log().requires_grad_()
    opt = torch.optim.LBFGS(
        [w, b], max_iter=180, history_size=16, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        loss = weighted_ce(F.linear(a, w, b), y) + 0.5 * penalty * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        w = w / scale
        return w, b - w @ mean


def select(data):
    tr, dev = data["train"], data["dev"]
    values = []
    for penalty in PENALTIES:
        w, b = learn(*tr, penalty)
        obj = weighted_ce(F.linear(dev[0], w, b), dev[1]).item()
        values.append((obj, penalty, w, b))
        print(f"L2 {penalty:g}  dev cross-entropy {obj:.6f}", flush=True)
    if not all(np.isfinite(v[0]) for v in values):
        raise ValueError("Nonfinite fit")
    _, strength, w, b = min(values, key=lambda z: z[0])
    return (
        w,
        b,
        {"selected_l2": strength, "dev_ce_by_l2": {str(p): v for v, p, _, _ in values}},
    )


def metrics(z, y):
    p = z.softmax(-1)
    count = len(p)
    hard = y.argmax(-1)
    predicted = p.argmax(-1)
    cm = torch.bincount((hard * 3 + predicted).flatten(), minlength=9).reshape(3, 3)
    return {
        "count": count,
        "ce": -(y * z.log_softmax(-1)).sum(-1).mean().item(),
        "mean_squared_distribution_error": (p - y).square().sum(-1).mean().item(),
        "mean_total_variation": (0.5 * (p - y).abs().sum(-1)).mean().item(),
        "dominant_band_matches": int(cm.trace()),
        "dominant_band_confusion_true_by_predicted": cm.tolist(),
    }


def evaluate(z, y):
    return {
        "city_centres": metrics(z[:, spec.CENTER], y[:, spec.CENTER]),
        "all_sites_correlated": metrics(z.flatten(0, 1), y.flatten(0, 1)),
    }


def fit(path, out):
    info = json.loads((path / "encoding.json").read_text())
    rows = json.loads((path / "manifest.json").read_text())
    if (
        info["dataset_sha256"] != MANIFEST
        or spec.digest(rows) != MANIFEST
        or sha(path / "features.npy") != info["features_sha256"]
        or sha(ROOT / "grid_llama.py") != info["encoder_sha256"]
        or info["base_sha256"] != FILES["llama.bin"][1]
        or info["h200_sha256"] != FILES["h200/model.pt"][1]
    ):
        raise ValueError("Unexpected feature or data identity")
    H = torch.from_numpy(np.load(path / "features.npy", allow_pickle=False))
    X = torch.tensor([r["grid"]["cells"] for r in rows], dtype=torch.float32)
    Y = torch.tensor([r["counts"] for r in rows], dtype=torch.float32) / lab.TRIALS
    if (
        H.shape != (len(rows), 81, 4096)
        or not torch.isfinite(H).all()
        or not torch.allclose(H.norm(dim=-1), torch.ones_like(H[..., 0]), atol=1e-5)
    ):
        raise ValueError("Unexpected hidden states")

    def split(t):
        return {
            k: (t[ids], Y[ids])
            for k in lab.COUNTS
            if (ids := [i for i, r in enumerate(rows) if r["split"] == k])
        }

    model = split(H)
    baseline = split(X)
    w, b, selection = select(model)
    simple_w, simple_b, simple = select(baseline)
    # Freeze the model before evaluating the last partition. No city-specific
    # offsets, label remapping, metadata terms or auxiliary inputs at inference.
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "head.npz", weight=w.numpy(), bias=b.numpy())
    x, y = model["test"]
    pred = F.linear(x, w, b)
    simple_pred = F.linear(baseline["test"][0], simple_w, simple_b)
    prior = model["train"][1][:, spec.CENTER].mean(0).log().expand_as(y)
    report = {
        "protocol": spec.OUTPUT,
        "purpose": "Predict six-minute synthetic queue occupancy bands from Llama site states.",
        "training": "SIMULATED",
        "real_road_validation": "UNKNOWN",
        "deployment": "Research only",
        "seed": lab.SEED,
        "cities": lab.COUNTS,
        "cells_per_city": spec.SITES,
        "buffer_km": 100,
        "excluded_demo_areas": list(lab.EXCLUDED),
        "draws": lab.TRIALS,
        "capacity": lab.CAPACITY,
        "ticks": lab.MINUTES,
        "labels": list(spec.LABELS),
        "capacity_cutoffs": [0.50, 0.85],
        "parameters": w.numel() + b.numel(),
        "frozen_encoder": info,
        "selection": selection,
        "head_sha256": sha(out / "head.npz"),
        "test": {
            "llama_grid": evaluate(pred, y),
            "inputs_only": dict(evaluate(simple_pred, y), selection=simple),
            "centre_frequency": evaluate(prior, y),
        },
        "site_order": "9 by 9, north-west first",
        "site_features": "normalized final Llama states after the H200 attention projection",
        "identities_by_split": {
            s: [r["geonames_id"] for r in rows if r["split"] == s] for s in lab.COUNTS
        },
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report["test"], indent=2))
    print("Head", report["head_sha256"], "report", sha(out / "report.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    fit(args.path, args.out)
