"""Secondary sensitivity checks on the frozen panel. Never used for fitting."""

import csv
import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from route_v2 import prepare
from route_world import burden, draws

DATA = ROOT / "routes/v2"
SIZES = (48, 192, 768, 3072)
REPEATS = 3


def simulate(context):
    results = []
    for r in prepare(context)["rows"]:
        # Nested budgets inside each of three independent repeats. Common across paths.
        samples = draws(r["base"], r["links"], [r["root"], 7331], REPEATS * max(SIZES))
        crossings = (burden(samples) >= 0.75).reshape(REPEATS, -1)
        results.append([100 * crossings[:, :size].mean(axis=-1) for size in SIZES])
    return results


def main():
    protocol = json.loads((DATA / "protocol.json").read_text())
    n = len(protocol["test"])
    reports = json.loads(gzip.decompress((DATA / "predictions.json.gz").read_bytes()))[
        :n
    ]
    with (DATA / "comparison.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["set"] == "test"]
    if len(rows) != 3 * n or [r["city"] for r in rows] != [
        c for c in protocol["test"] for _ in range(3)
    ]:
        raise ValueError("Incomplete city panel")
    with ProcessPoolExecutor(3) as pool:
        scores = np.array(
            list(pool.map(simulate, [r["context"] for r in reports]))
        ).reshape(3 * n, len(SIZES), REPEATS)
    col = lambda key: np.array([float(r[key]) for r in rows])
    target = col("reference")
    mae = np.abs(scores - target[:, None, None]).mean(0)
    shift = np.abs(col("score") - col("no_llama"))
    groups = {}
    for name, mask in [
        ("interior", (target > 5) & (target < 95)),
        ("near_limits", (target <= 5) | (target >= 95)),
    ]:
        groups[name] = {
            "paths": int(mask.sum()),
            "mae": {
                k: float(np.abs(col(k) - target)[mask].mean())
                for k in ("mc48", "score", "no_llama")
            }
            if mask.any()
            else {},
        }
    results = {
        "secondary": True,
        "simulation_only": True,
        "seed_suffix": 7331,
        "repeats": REPEATS,
        "raw_mae": {
            size: {"mean": float(m.mean()), "repeats": m.tolist()}
            for size, m in zip(SIZES, mae, strict=True)
        },
        "absolute_selector_shift": {
            "median": float(np.median(shift)),
            "max": float(shift.max()),
        },
        "argmax_counts": [
            np.bincount(
                [
                    j
                    for r in reports
                    for j in r["inference"]["probe"]["passes"][i]["chosen"]
                ],
                minlength=6,
            ).tolist()
            for i in range(2)
        ],
        "reference_groups": groups,
    }
    (DATA / "diagnostics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(results)


if __name__ == "__main__":
    main()
