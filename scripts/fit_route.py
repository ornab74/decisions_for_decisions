"""Fit event and route heads on disjoint synthetic worlds. Run from repo root."""

import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta

import numpy as np
import torch
from torch import nn

from route_map import build, corridor
from route_quantum import evolve, shell
from route_world import aggregate, burden, draws, features, geometry, point

torch.set_num_threads(2)
torch.manual_seed(107)
rng = np.random.default_rng(1141)
params = {}


def fit(name, x, y, width, epochs):
    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    mu, sd = x.mean(0), x.std(0).clamp_min(0.02)
    z = (x - mu) / sd
    net = nn.Sequential(
        nn.Linear(x.shape[1], width),
        nn.Tanh(),
        nn.Linear(width, y.shape[1]),
        nn.Sigmoid(),
    )
    optim = torch.optim.AdamW(net.parameters(), lr=0.008)
    for epoch in range(epochs):
        for ids in torch.randperm(len(x)).split(512 if name == "event" else 128):
            loss = nn.functional.mse_loss(net(z[ids]), y[ids])
            optim.zero_grad()
            loss.backward()
            optim.step()
    params[name + "_mu"] = mu.numpy()
    params[name + "_sd"] = sd.numpy()
    for p, t in net.named_parameters():
        params[name + "_" + p] = t.detach().numpy()

    def predict(a):
        with torch.no_grad():
            return net((torch.tensor(a, dtype=torch.float32) - mu) / sd).numpy()

    return predict


def case(i):
    rng = np.random.default_rng([1141, i])
    a = [rng.uniform(-70, 70), rng.uniform(-179, 179)]
    b = point(*a, rng.uniform(0, 6.28), rng.uniform(0.3, 480))
    ctx = geometry(
        a,
        b,
        "Synthetic",
        datetime(2027, 1, 1, tzinfo=UTC) + timedelta(minutes=int(rng.integers(525600))),
        i,
        "SIMULATED",
        "scenario",
    )
    maps, paths = build(ctx)
    channel = shell(ctx)
    result = []
    for ys in paths:
        _, (base, links, _, _) = corridor(ctx, maps, ys)
        if i % 8 == 0:
            links = np.zeros_like(links)
        elif i % 8 != 1:
            links, _ = evolve(base, links, channel["visibility"])
        pilot = draws(base, links, [i, 4], 6)
        ref = draws(base, links, [i, 12], 192)
        extra = draws(base, links, [i, 16], 48)
        result.append(
            (
                features(base, links, pilot),
                ref.mean(0),
                float((burden(ref) >= 0.75).mean()),
                float((burden(pilot) >= 0.75).mean()),
                extra.mean(0),
                float((burden(extra) >= 0.75).mean()),
            )
        )
    return result


def refine(pred, extra, mask):
    return np.where(mask, pred * 0.25 + extra * 0.75, pred)


def main():
    train, stack, cal, test = 1152, 768, 240, 288
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, group in enumerate(
            pool.map(case, range((train + stack + test + cal) // 3), chunksize=3)
        ):
            rows.extend(group)
            if i % 50 == 0:
                print(i, flush=True)
    x, y, r, pilot, extra, mc = map(np.array, zip(*rows))
    event = fit("event", np.concatenate(x[:train]), np.concatenate(y[:train]), 64, 42)
    start = train + stack
    p = event(x[train:])
    # Vary refinement during stacking without seeing any held-out labels.
    data = []
    labels = []
    for j, pred in enumerate(p[:stack]):
        for n in (0, 1, 2):
            mask = np.zeros_like(pred, bool)
            for k in range(4):
                ids = rng.choice(6, n, replace=False)
                mask[8 * k : 8 * k + 8, ids] = True
            data.append(
                np.r_[aggregate(refine(pred, extra[train + j], mask)), mc[train + j]]
            )
            labels.append([r[train + j]])
    score = fit("route", np.array(data), np.array(labels), 24, 65)
    raw = p[stack:]
    pre = score(
        np.array([np.r_[aggregate(a), mc[k + start]] for k, a in enumerate(raw)])
    ).flatten()
    err = abs(pre[:cal] - r[start : start + cal]).reshape(-1, 3).max(1)
    radius = np.sort(err)[int(np.ceil(0.9 * (1 + len(err)))) - 1]
    params["radius"] = np.array(radius)
    start += cal
    pred = raw[cal:]
    ref = y[start:]
    out = pre[cal:]

    def error(a, b):
        return round(float(np.abs(a - b).mean() * 100), 4)

    test_y = r[start:]
    folder = ROOT / "routes"
    folder.mkdir(exist_ok=True)
    dest = folder / "heads.npz"
    np.savez(dest, **params)
    report = {
        "worlds": len(rows) // 3,
        "calibration_routes": cal,
        "radius_points": float(radius * 100),
        "simultaneous_coverage": float(
            (abs(out - r[start:]).reshape(-1, 3).max(1) <= radius).mean()
        ),
        "mc48_route_mae": error(mc[start:], r[start:]),
        "event_training_routes": train,
        "stacking_routes": stack,
        "held_out_routes": test,
        "target_draws_per_route": 192,
        "pilot_draws": 6,
        "seed": 1141,
        "torch_seed": 107,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "route_mae": error(out, test_y),
        "pilot_route_mae": error(pilot[start:], test_y),
        "constant_route_mae": error(np.median(r[train:start]), test_y),
        "event_mae": error(pred, ref),
        "pilot_event_mae": error(x[start:, :, 10:16], ref),
        "event_mae_by_class": [error(pred[:, :, i], ref[:, :, i]) for i in range(6)],
        "simulated_only": True,
        "selector_used_in_holdout": False,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }
    print(report)
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
