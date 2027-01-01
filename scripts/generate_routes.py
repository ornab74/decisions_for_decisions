"""Generate the larger training corpus in independent reproducible shards."""

import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta

import numpy as np

from route_features import DRAWS, labels, summarize
from route_map import build, corridor
from route_quantum import evolve, shell
from route_world import draws, geometry, point

PROBES = 8
REF = 384
SHARD = 16
WORLDS = 3328


def example(i):
    rng = np.random.default_rng([28581, i])
    a = [rng.uniform(-70, 70), rng.uniform(-179, 179)]
    b = point(*a, rng.uniform(0, 6.28), rng.uniform(0.3, 480))
    ctx = geometry(
        a,
        b,
        "Synthetic",
        datetime(2027, 1, 1, tzinfo=UTC) + timedelta(minutes=int(rng.integers(525600))),
        i + 17000,
        "SIMULATED",
        "scenario",
    )
    maps, paths = build(ctx)
    vis = np.array(shell(ctx)["visibility"])
    rows = []
    for path in paths:
        _, (base, edges, _, _) = corridor(ctx, maps, path)
        links, q = evolve(base, edges, vis)
        raw = draws(base, links, [941, i, 1], PROBES * DRAWS).reshape(
            PROBES, DRAWS, 32, 6
        )
        margins, windows, events = summarize(raw)
        ref = draws(base, links, [941, i, 2], REF)
        rows.append(
            (
                base,
                links,
                vis,
                q["probability"],
                margins,
                windows,
                events,
                labels(ref),
                ref.mean(0),
            )
        )
    return rows


def shard(job):
    folder, k = job
    path = folder / f"worlds-{k:04}.npz"
    if path.exists():
        return k
    rows = [r for i in range(k * SHARD, (k + 1) * SHARD) for r in example(i)]
    data = [np.array(column, dtype=np.float32) for column in zip(*rows, strict=True)]
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(
            f,
            **dict(
                zip(
                    (
                        "base",
                        "links",
                        "vis",
                        "prob",
                        "margins",
                        "windows",
                        "events",
                        "target",
                        "event_target",
                    ),
                    data,
                    strict=True,
                )
            ),
        )
    tmp.replace(path)
    return k


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in pool.map(shard, [(args.folder, k) for k in range(WORLDS // SHARD)]):
            if i % 4 == 0 or i + 1 == WORLDS // SHARD:
                print(i + 1, "shards", round(time.monotonic() - start, 2), flush=True)
