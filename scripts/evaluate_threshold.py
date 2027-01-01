"""Prespecified matched city test, including a frozen predictions file before scoring."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from local_engine import LocalClient
from route_estimator import PIN
from route_v2 import forecast, independent_audit
from route_world import scenario

OUT = ROOT / "routes/v2"
METRICS = ("score", "mc48", "smooth", "no_llama", "no_wave_uniform")
PROTOCOL = json.loads((OUT / "protocol.json").read_text())


def evaluate(rows):
    """Paired resampling of cities, preserving all three related paths."""
    n = len(PROTOCOL["test"])
    if len(rows) != 3 * n or [row["city"] for row in rows] != [
        x for x in PROTOCOL["test"] for _ in range(3)
    ]:
        raise ValueError("Incomplete city panel")
    target = np.array([r["reference"] for r in rows])
    index = np.random.default_rng(916).integers(n, size=(20000, n))
    data = {}
    errors = {}
    for m in METRICS:
        x = np.array([r[m] for r in rows])
        if not np.isfinite(x).all() or x.min() < 0 or x.max() > 100:
            raise ValueError("Invalid score")
        errors[m] = abs(x - target)
        data[m] = {
            "mae": float(errors[m].mean()),
            "rmse": float(np.sqrt(((x - target) ** 2).mean())),
            "band_accuracy": float(
                np.mean(np.minimum(2, x * 3 // 100) == np.minimum(2, target * 3 // 100))
            ),
        }

    def contrast(a, b):
        delta = errors[b] - errors[a]
        city = delta.reshape(n, 3).mean(1)
        return {
            "mean_mae_reduction": float(delta.mean()),
            "bootstrap95": np.percentile(city[index].mean(1), [2.5, 97.5]).tolist(),
            "paths_better": int((delta > 0).sum()),
            "cities_better": int((city > 0).sum()),
        }

    return {
        "held_out_cities": n,
        "paths": len(rows),
        "bootstrap_clusters": n,
        "model": PIN,
        "metrics": data,
        "improvement_vs_raw": contrast("score", "mc48"),
        "selector_contribution": contrast("score", "no_llama"),
        "wave_contribution_uniform": contrast("no_llama", "no_wave_uniform"),
        "simulation_only": True,
    }


def ref(report):
    return independent_audit(report, PROTOCOL["audit_draws"])["reference"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    names = PROTOCOL["test"] + PROTOCOL["previous_examples"]
    contexts = [
        scenario(
            city,
            at=datetime.fromisoformat(PROTOCOL["clock"]),
            seed=PROTOCOL["scenario_seed"],
        )
        for city in names
    ]
    predictions = OUT / "predictions.json.gz"
    if not args.audit_only:
        if predictions.exists():
            raise FileExistsError(
                "Use --audit-only to check frozen forecasts or a clean output directory"
            )
        client = LocalClient(
            args.models, args.device, lambda *event: print(*event, flush=True)
        )
        try:
            reports = forecast(client, contexts)
        finally:
            client.close()
        content = json.dumps(
            reports, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
        predictions.write_bytes(gzip.compress(content, compresslevel=6, mtime=0))
    sha = hashlib.sha256(predictions.read_bytes()).hexdigest()
    print("Forecasts locked", sha, flush=True)
    reports = json.loads(gzip.decompress(predictions.read_bytes()))
    if len(reports) != len(contexts) or any(
        r["context"] != c or r["inference"]["heads_sha256"] != PIN
        for r, c in zip(reports, contexts, strict=True)
    ):
        raise ValueError("Panel or model mismatch")
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, (r, outcomes) in enumerate(
            zip(reports, pool.map(ref, reports), strict=True)
        ):
            for path, y in zip(r["routes"], outcomes, strict=True):
                rows.append(
                    dict(
                        city=names[i],
                        set="test" if i < len(PROTOCOL["test"]) else "previous",
                        path=path["name"],
                        km=path["km"],
                        **{m: path[m] for m in METRICS},
                        reference=y,
                    )
                )
            if i % 8 == 0:
                print("Audited", i + 1, flush=True)
    with (OUT / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    results = evaluate([r for r in rows if r["set"] == "test"])
    results["predictions_sha256"] = sha
    results["previous_mae"] = {
        m: float(
            np.mean(
                [abs(r[m] - r["reference"]) for r in rows if r["set"] == "previous"]
            )
        )
        for m in METRICS
    }
    (OUT / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results, flush=True)


if __name__ == "__main__":
    main()
