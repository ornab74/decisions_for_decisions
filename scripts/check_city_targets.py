"""Compare the four frozen desktop predictions with fresh numerical rollouts.

This offline evaluation never feeds a target back to the application. The
simulation that generated training labels is not an independent field source.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import grid_spec as spec
import grid_training as lab
from scripts.verify_receipts import check_comparison, inspect

CITIES = ("London", "Sydney", "Seattle", "Tokyo")
SEED = 80000
BATCHES = 256


def compare():
    receipts = [
        json.loads((ROOT / "results/v3-desktop" / f"{name.lower()}.json").read_bytes())
        for name in CITIES
    ]
    rows = [inspect(data) for data in receipts]
    check_comparison(rows)
    results = {}
    for i, (name, data, row) in enumerate(zip(CITIES, receipts, rows, strict=True)):
        if (
            row["destination"].split(",")[0] != name
            or row["at_utc"] != "2027-01-01T06:30:00+00:00"
            or row["weather_mode"] != "simulation"
            or row["coupling"] != spec.DEFAULT_COUPLING
        ):
            raise ValueError("Expected the original four-city desktop run")
        start = SEED + i * BATCHES
        grid = data["model_input"]
        counts = np.zeros(len(spec.LABELS), dtype=np.int64)
        for seed in range(start, start + BATCHES):
            counts += lab.simulate(grid, seed)[spec.CENTER]
        if counts.sum() != BATCHES * lab.TRIALS:
            raise ValueError("Incomplete simulation")
        target = counts / counts.sum()
        probs = np.array([row["nonlocal_p_" + k] for k in spec.LABELS])
        results[name] = {
            "input_sha256": spec.digest(grid),
            "receipt_sha256": row["receipt_sha256"],
            "first_seed": start,
            "last_seed": start + BATCHES - 1,
            "counts": counts.tolist(),
            "rollout_frequencies": target.tolist(),
            "rollout_band": spec.LABELS[int(target.argmax())],
            "desktop_softmax": probs.tolist(),
            "desktop_band": row["nonlocal_band"],
            "total_variation": float(abs(probs - target).sum() / 2),
        }
    return {
        "purpose": "Post-fit diagnostic on demonstration inputs. No training, threshold or hyperparameter changes.",
        "reference": "Synthetic queue generator used for training, with new random draws. No road observations.",
        "class_order": list(spec.LABELS),
        "numpy": str(np.__version__),
        "trials_per_seed": lab.TRIALS,
        "trials_per_city": lab.TRIALS * BATCHES,
        "center_index": spec.CENTER,
        "cities": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(compare(), indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
