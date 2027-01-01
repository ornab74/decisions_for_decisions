"""Extract scaled-wave and three-section features from the simulation shards."""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from route_features import design, route_inputs


def transform(file):
    with np.load(file, allow_pickle=False) as z:
        physical = np.stack(
            [
                route_inputs(*args)
                for args in zip(z["base"], z["links"], z["vis"], z["prob"], strict=True)
            ]
        )
        x, q, f = design(physical, z["margins"], z["windows"], z["events"])
        return {"x": x, "q": q, "f": f, "y": z["target"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    for i in range(208):
        filename = args.folder / f"worlds-{i:04}.npz"
        end = time.monotonic() + 180
        while args.wait and not filename.exists() and time.monotonic() < end:
            time.sleep(1)
        dest = args.folder / f"design-{i:04}.npz"
        if not dest.exists():
            result = transform(filename)
            with dest.with_suffix(".tmp").open("wb") as file:
                np.savez(file, **result)
            dest.with_suffix(".tmp").replace(dest)
        if i % 10 == 0:
            print(i, flush=True)
