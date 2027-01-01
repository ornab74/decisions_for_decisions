"""Post hoc sensitivity analysis of the frozen destination model, without outcomes.

These are designed inputs, not a sample of travel. No training or network access.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import itertools
import json
from datetime import UTC, datetime

import numpy as np

import lattice
from historical_v1 import data
from live_client import LABELS
from places import Place

LATITUDES = (-65, -50, -30, 0, 30, 50, 65)
PEOPLE = (1000, None, 100000, 1000000, 4000000)
DATES = ((1, 15), (1, 16), (7, 16), (7, 17))


def audit():
    table = data()[2]["model"]
    p = np.asarray(table["predictions"]["conditions"]).reshape(7, 4, 3)
    p /= p.sum(2, keepdims=True)
    dry_weight = min(
        lattice.prior(night, cold)[0]
        for night, cold in itertools.product((0, 1), repeat=2)
    )
    # Without reports, all 81 cells use the same environmental weights.
    # Dry exposure is minimized by the largest night and cold inputs.
    lower = float(dry_weight * p[0, :, 0].min())
    if lower <= 0.5:
        raise ValueError("Dry contribution no longer forces a Low conditions median")
    counts = np.zeros((3, 3), dtype=int)
    differences, transfers = [], []
    summary = {k: {"count": 0, "split_votes": 0} for k in LABELS}
    extrema = {k: {"min": 1.0, "max": 0.0} for k in LABELS}
    for lat, population, date, hour in itertools.product(
        LATITUDES, PEOPLE, DATES, range(24)
    ):
        place = Place("Design point", lat, 0.0, population, None, None, "design")
        time = datetime(2027, *date, hour, tzinfo=UTC)
        plan = lattice.field(place, time, [])
        result = lattice.integrate(plan, table["predictions"]["risk"])
        local = result["local"]
        full = result["nonlocal"]
        category = full["label"]
        summary[category]["count"] += 1
        summary[category]["split_votes"] += int(len(set(result["member_bands"])) > 1)
        counts[LABELS.index(local["label"]), LABELS.index(category)] += 1
        changes = []
        for band, value in full["scores"].items():
            extrema[band]["min"] = min(value, extrema[band]["min"])
            extrema[band]["max"] = max(value, extrema[band]["max"])
            changes.append(abs(local["scores"][band] - value))
        differences.append(max(changes))
        transfers.append(result["occupancy_shift"])
    return {
        "study": "Post hoc input sensitivity. No observations or accuracy estimates.",
        "checkpoint": table["checkpoint_sha256"],
        "weather_reports": 0,
        "design": {
            "latitude_deg": LATITUDES,
            "longitude_deg": 0,
            "population": PEOPLE,
            "dates": [datetime(2027, *d).date().isoformat() for d in DATES],
            "hours_utc": list(range(24)),
        },
        "n": int(counts.sum()),
        "conditions_head_dry_contribution_lower_bound": lower,
        "dry_prior_lower_bound": float(dry_weight),
        "risk_by_band": summary,
        "risk_score_ranges": extrema,
        "labels": LABELS,
        "local_rows_nonlocal_columns": counts.tolist(),
        "median_occupancy_total_variation": float(np.median(transfers)),
        "median_largest_band_change": float(np.median(differences)),
        "max_absolute_band_change": float(np.max(differences)),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
