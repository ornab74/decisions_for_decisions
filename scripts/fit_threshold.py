"""World-disjoint conditional route training. No access to evaluation cities or audit outcomes."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn

from route_estimator import estimate, logit, votes

torch.set_num_threads(2)
OUT = ROOT / "routes/v2"


def load(folder, first, last):
    frames = []
    for i in range(first, last):
        with np.load(folder / f"design-{i:04}.npz", allow_pickle=False) as f:
            frames.append(dict(f))
    return {k: np.concatenate([row[k] for row in frames]) for k in frames[0]}


def mae(pred, y):
    return round(float(np.abs(pred - y).mean() * 100), 5)


def fit(train, dev, key, params, epochs=26):
    torch.manual_seed(98041)

    def read(d):
        x = d["x"]
        a = np.concatenate((x, d["q"]), -1) if key == "full" else x
        return [
            torch.tensor(b, dtype=torch.float32)
            for b in (
                a.reshape(-1, a.shape[-1]),
                d["f"].reshape(-1, 6, 6),
                logit(x[:, :, 1].flatten()),
                np.repeat(d["y"], x.shape[1]),
            )
        ]

    x, f, prior, y = read(train)
    vx, vf, vprior, vy = read(dev)

    def standardize(a, b):
        mu = a.mean(0)
        sd = a.std(0).clamp_min(0.006)
        return mu, sd, ((a - mu) / sd).clamp(-6, 6), ((b - mu) / sd).clamp(-6, 6)

    xm, xs, x, vx = standardize(x, vx)
    fm, fs, f, vf = standardize(f, vf)
    layers = nn.ModuleList(
        [
            nn.Linear(x.shape[-1], 64),
            nn.Linear(64, 20),
            nn.Linear(6, 20, bias=False),
            nn.Linear(20, 1),
        ]
    )

    def forward(x, f, prior):
        h = torch.tanh(layers[0](x))
        z = torch.tanh(layers[1](h)[:, None] + layers[2](f))
        return prior[:, None] + layers[3](z).squeeze(-1)

    optimizer = torch.optim.AdamW(layers.parameters(), lr=0.004, weight_decay=0.03)
    best = None
    for epoch in range(epochs):
        for idx in torch.randperm(len(x)).split(768):
            out = forward(x[idx], f[idx], prior[idx])
            labels = y[idx, None].expand_as(out)
            loss = nn.functional.binary_cross_entropy_with_logits(out, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pred = forward(vx, vf, vprior).sigmoid().mean(1)
            error = float((pred - vy).abs().mean())
            if best is None or error < best[0]:
                best = (
                    error,
                    epoch + 1,
                    {k: v.clone() for k, v in layers.state_dict().items()},
                )
    layers.load_state_dict(best[2])
    a, c, d, g = layers
    for name, value in {
        "xm": xm,
        "xs": xs,
        "fm": fm,
        "fs": fs,
        "a": a.weight.T,
        "b": a.bias,
        "c": c.weight.T,
        "d": d.weight.T,
        "e": c.bias,
        "g": g.weight.T,
        "offset": g.bias,
    }.items():
        params[key + "_" + name] = value.detach().contiguous().numpy()
    predicted = estimate(dev, params, key).mean(-1)
    metric = mae(predicted, dev["y"][:, None])
    assert abs(metric - 100 * best[0]) < 0.001
    return {"best_epoch": best[1], "validation_mae": metric}


def fit_gate(folder, params):
    from route_gate_data import calibration_rows

    from route_probe import check_probe

    d = load(folder, 0, 10)
    data = json.loads((OUT / "gate-data.json").read_text())
    check_probe(data, calibration_rows(folder), data["device"])
    v = votes(data)
    experts = estimate(d, params)[:, 0]
    z = np.stack(
        [experts.mean(-1), (experts * v[:, 0]).sum(-1), (experts * v[:, 1]).sum(-1)], -1
    )
    # Fit routing reliability using genuine frozen-backbone decisions, not random actions.
    candidates = (
        np.array([[20 - i - j, i, j] for i in range(21) for j in range(21 - i)], float)
        / 20
    )
    scores = z @ candidates.T
    cal = 384
    objective = np.mean((scores[:cal] - d["y"][:cal, None]) ** 2, axis=0)
    # Mild shrinkage towards balanced routing on the small calibration set.
    objective += 0.00001 * np.sum((candidates - 1 / 3) ** 2, 1)
    gate = candidates[objective.argmin()]
    params["gate"] = gate
    return {
        "weights_pooled_nomination_challenge": gate.tolist(),
        "calibration_paths": cal,
        "check_paths": len(z) - cal,
        "check_mae": mae(z[cal:] @ gate, d["y"][cal:]),
        "check_uniform_mae": mae(z[cal:, 0], d["y"][cal:]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    params = {}
    stage = args.folder / "stage.npz"
    if not args.gate_only:
        train = load(args.folder, 10, 192)
        dev = load(args.folder, 192, 208)
        report = {
            "worlds": 3328,
            "paths": 9984,
            "fit_paths": len(train["y"]),
            "fit_probes": int(train["x"].shape[1] * len(train["y"])),
            "input_draws": 48,
            "label_draws": 384,
            "validation_paths": len(dev["y"]),
            "validation_raw48_mae": mae(dev["x"][:, :, 0], dev["y"][:, None]),
            "validation_smooth_mae": mae(dev["x"][:, :, 1], dev["y"][:, None]),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "simulation_only": True,
        }
        for key in ("plain", "full"):
            report[key] = fit(train, dev, key, params)
            print(key, report, flush=True)
        np.savez(stage, **params)
        stage.with_suffix(".json").write_text(json.dumps(report))
    if args.fit_only:
        return
    with np.load(stage, allow_pickle=False) as f:
        params = dict(f)
    report = json.loads(stage.with_suffix(".json").read_text())
    report["gate"] = fit_gate(args.folder, params)
    dest = OUT / "threshold.npz"
    np.savez(dest, **params)
    report["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    print(report, flush=True)
    (OUT / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
