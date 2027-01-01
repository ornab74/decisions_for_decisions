"""Collect fresh 7B decisions on disjoint synthetic calibration worlds."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from local_engine import LocalClient
from route_probe import KEYS


def calibration_rows(folder):
    rows = []
    for shard in range(10):
        with np.load(folder / f"worlds-{shard:04}.npz", allow_pickle=False) as data:
            for i in range(len(data["base"])):
                rows.append(
                    {
                        k: (
                            data[k][i, 0] if k in ("events", "windows") else data[k][i]
                        ).tolist()
                        for k in KEYS
                    }
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    client = LocalClient(
        args.models,
        args.device,
        lambda *s: print(time.strftime("%H:%M:%S"), *s, flush=True),
    )
    try:
        rows = calibration_rows(args.folder)
        response = client.route_probe(rows)
        (ROOT / "routes/v2/gate-data.json").write_text(
            json.dumps(response, allow_nan=False) + "\n"
        )
        print("Done", len(rows), response["elapsed_ms"])
    finally:
        client.close()
