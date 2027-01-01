"""Independent simulated queue labels for the spatial Llama readout.

Data here never enters the application. A target is the frequency of three
storage bands at minute six, estimated with 256 seeded stochastic rollouts.
"""

import csv
import gzip
import io
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

import city_grid
import grid_spec as spec
import places

SEED = 39017
MANIFEST = "043dd439a64c4120ce758ce0cae9312036baa9b479e2d60ab5180c5a6feb36bc"
COUNTS = {"train": 96, "dev": 16, "test": 24}
EXCLUDED = ("Seattle, WA", "London, UK", "Sydney, AU", "Tokyo, JP")
TRIALS = 256
CAPACITY = 24
MINUTES = 6


def read_dataset(path):
    """Load the pinned, public training split without a time zone dependency."""
    import hashlib
    import json

    from weights import verify_file

    verify_file("spatial/training.json.gz", path)
    with gzip.open(path, "rb") as stream:
        payload = stream.read(1_000_000)
    if hashlib.sha256(payload).hexdigest() != MANIFEST:
        raise ValueError("Unexpected uncompressed grid training manifest")
    return json.loads(payload)


def population_pool():
    # Keep whole cities apart and reserve a 100 km buffer around demonstration sites.
    demos = [places.resolve(s) for s in EXCLUDED]
    with gzip.open(
        io.BytesIO(places.checked("places.csv.gz", places.PLACE_SHA)),
        "rt",
        encoding="utf-8",
    ) as f:
        rows = [r for r in csv.reader(f) if int(r[6]) >= 10000 and r[7]]
    points = np.array([(float(r[4]), float(r[5])) for r in rows])
    allowed = np.array(
        [places.distances(p.lat, p.lon, points) >= 100 for p in demos]
    ).all(0)
    groups = [[], [], []]
    for r, ok in zip(rows, allowed, strict=True):
        if ok:
            groups[int(int(r[6]) >= 100000) + int(int(r[6]) >= 1000000)].append(r)
    return groups


def cases():
    rng = np.random.default_rng(SEED)
    groups = population_pool()
    for group in groups:
        rng.shuffle(group)
    used = set()
    for split, n in COUNTS.items():
        for i in range(n):
            r = groups[i % 3].pop()
            zone = ZoneInfo(r[7])
            local = datetime(2026, 1, 1, tzinfo=zone) + timedelta(
                days=int(rng.integers(365)),
                minutes=int(rng.integers(1440))
                if i % 2 == 0
                else int(rng.choice([480, 1050]) + rng.integers(-90, 91)),
            )
            location = places.Place(
                places.describe((r[1], r[2], r[3])),
                float(r[4]),
                float(r[5]),
                int(r[6]),
                r[7],
                r[0],
                "city centre",
            )
            if r[0] in used:
                raise ValueError("A training location was repeated")
            used.add(r[0])
            grid, _ = city_grid.prepare(location, local.astimezone(UTC), [])
            # Perturb the synthetic field only in training/evaluation, independently
            # of city identity. Include dry, reduced-capacity and visibility cases.
            mode = (
                "ordinary",
                "ordinary",
                "pulse",
                "weather",
                "weather",
                "pulse",
                "ordinary",
                "ordinary",
            )[i % 8]
            if split == "train" and (i // 3) % 4 == 3:
                grid["coupling"] = 0.0 if (i // 3) % 8 == 3 else 1.6
            if mode != "ordinary":
                field = np.asarray(grid["cells"])
                offset = rng.uniform(-3, 3, size=2)
                pulse = np.exp(
                    -np.square(spec.XY - offset).sum(1)
                    / (2 * rng.uniform(1.2, 3.7) ** 2)
                )
                if mode == "pulse":
                    field[:, :2] += (0.32 + 0.68 * pulse[:, None]) * rng.uniform(
                        -0.30, 0.55, (1, 2)
                    )
                else:
                    field[:, 2:] += (0.22 + 0.78 * pulse[:, None]) * rng.uniform(
                        0.3, 0.92, (1, 2)
                    )
                grid["cells"] = field.clip(0, 1).round(6).tolist()
            spec.validate(grid)
            yield split, i, r[0], mode, grid


def simulate(grid, seed):
    """Numerical teacher, never invoked on live scans and independent of Llama."""
    spec.validate(grid)
    rng = np.random.default_rng(seed)
    initial, demand, grip, sight = np.asarray(grid["cells"]).T
    shape = (TRIALS, spec.SITES)
    queue = rng.binomial(CAPACITY, initial, size=shape)
    near = spec.NEAR / spec.NEAR.sum(1, keepdims=True)
    # Independent geometric transport law for spillback. Long-distance
    # demand sources are cells >=3 km away with exponentially decaying reach.
    distant = np.where(spec.DIST >= 3, np.exp(-spec.DIST / 3), 0.0)
    distant /= distant.sum(1, keepdims=True)
    route = (near + grid["coupling"] * distant) / (1 + grid["coupling"])
    for _ in range(MINUTES):
        upstream = (queue / CAPACITY) @ route.T
        arrivals = rng.poisson(1.3 + 5.0 * demand + 1.8 * upstream)
        service = rng.poisson(
            6.6 * (1 - 0.5 * grip) * (1 - 0.4 * sight) * (1 - 0.22 * upstream)
        )
        queue = (queue + arrivals - service).clip(0, CAPACITY)
    band = np.digitize(queue / CAPACITY, [0.5, 0.85])
    counts = np.eye(3, dtype=int)[band].sum(0)
    if (
        counts.shape != (spec.SITES, 3)
        or (counts < 0).any()
        or not (counts.sum(1) == TRIALS).all()
    ):
        raise ValueError("Invalid rollout counts")
    return counts


def dataset():
    rows = []
    for j, (split, i, identity, mode, grid) in enumerate(cases()):
        counts = simulate(grid, SEED + 1000 + j)
        rows.append(
            {
                "split": split,
                "index": i,
                "geonames_id": identity,
                "regime": mode,
                "grid": grid,
                "trials": TRIALS,
                "counts": counts.tolist(),
            }
        )
    return rows
