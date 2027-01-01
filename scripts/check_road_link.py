"""Offline paired contrast for the proposed physical road link. No automatic data collection."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from route_review import validate


def lock(path):
    # One immutable choice BEFORE outcomes. Compare the same scorer with and without quantum links.
    data = json.loads(path.read_text())
    validate(data)
    full = float(np.mean([r["no_selector"] for r in data["routes"]]))
    control = float(np.mean([r["classical_links"] for r in data["routes"]]))
    for score in (full, control):
        if not 0 <= score <= 100:
            raise ValueError("Invalid simulation score")
    return {
        "receipt": data["receipt_sha256"],
        "world": data["scenario_id"],
        "quantum": full,
        "classical": control,
    }


def compare(locks, pairs):
    """One event and one matched non-event in each prespecified independent pair."""
    table = {r["receipt"]: r for r in locks}
    if len(table) != len(locks) or len({r["world"] for r in locks}) != len(locks):
        raise ValueError("Duplicate receipt or world")
    seen = set()
    deltas = []
    for pair in pairs:
        case, ref = pair["event"], pair["matched_non_event"]
        if (
            case == ref
            or case in seen
            or ref in seen
            or case not in table
            or ref not in table
        ):
            raise ValueError("Pairs must contain unique locked runs")
        seen.update([case, ref])

        def effect(k):
            return table[k]["quantum"] - table[k]["classical"]

        deltas.append(effect(case) - effect(ref))
    if not deltas or seen != set(table):
        raise ValueError("Expected complete matched pairs")
    if not all(map(math.isfinite, deltas)):
        raise ValueError("Nonfinite contrast")
    # Conditional randomization null, swapping labels only within matched pairs.
    rng = np.random.default_rng(803)
    observed = float(np.mean(deltas))
    hits = 0
    for _ in range(100):
        signs = rng.choice([-1, 1], size=(100, len(deltas)))
        hits += int((np.abs((signs * deltas).mean(1)) >= abs(observed) - 1e-12).sum())
    return {
        "pairs": len(deltas),
        "mean_incremental_contrast_points": observed,
        "two_sided_swap_p": (hits + 1) / 10001,
        "swaps": 10000,
        "outcome_source": "IMPORTED, unverified",
        "physical_link_established": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    pre = sub.add_parser("lock")
    pre.add_argument("scan", type=Path)
    post = sub.add_parser("compare")
    post.add_argument("pairs", type=Path)
    post.add_argument("locks", nargs="+", type=Path)
    args = parser.parse_args()
    if args.mode == "lock":
        result = lock(args.scan)
    else:
        with args.pairs.open(encoding="utf-8-sig") as stream:
            result = compare(
                [json.loads(p.read_text()) for p in args.locks], csv.DictReader(stream)
            )
    print(json.dumps(result, indent=2, allow_nan=False))
