"""Check destination receipt consistency without loading model weights or making a scan.

For a fresh trace of real model operations, use scripts/audit_grid.py.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import grid_spec as spec
from live_client import SOURCES, decode, encode, require_backend
from weights import FILES


def inspect(data):
    """Recompute the digests and centre predictions independently of the UI."""
    payload = dict(data)
    claimed = payload.pop("receipt_sha256")
    elapsed = payload.pop("elapsed_ms")
    if hashlib.sha256(encode(payload)).hexdigest() != claimed:
        raise ValueError("Receipt digest mismatch")
    grid = spec.validate(data["model_input"])
    meta = data["inference"]
    raw = data["model_logits"]
    backend = require_backend(data["backend"], "llama")
    spec.require_result({"inference": meta, "logits": raw}, grid)
    if (
        data["schema"] != "destination-grid-v2"
        or backend["grid_protocol"] != spec.OUTPUT
        or backend["spatial_head_sha256"] != FILES["spatial/head.npz"][1]
        or backend["engine"] != meta["device"]
        or data["source"] not in SOURCES
        or data["class_order"] != list(spec.LABELS)
        or data["center_index"] != spec.CENTER
        or data["site_count"] != spec.SITES
        or data["model_scores_sha256"] != spec.digest(raw["nonlocal"])
        or data["observed_road_risk"] != "UNKNOWN"
        or data["simulation_only"] is not True
        or data["review_required"] is not True
        or data["control"]["used_for_decision"] is not False
        or data["lattice"]["local_time"] != grid["at"]
        or data["lattice"]["coupling"] != grid["coupling"]
        or data["lattice"]["strongest_far"] != spec.strongest_far(meta)
        or spec.clean_name(data["destination"]["match"]) != grid["name"]
        or not spec.number(elapsed, 0, 1e10)
    ):
        raise ValueError("Receipt metadata does not match the scan")
    row = {
        "destination": grid["name"],
        "at_utc": data["query_time_utc"],
        "local_time": grid["at"],
        "weather_mode": data["weather"]["mode"],
        "coupling": grid["coupling"],
        "scan_id": meta["scan_id"],
        "device": meta["device"],
    }
    for arm in ("nonlocal", "local"):
        logits = raw[arm][spec.CENTER]
        exp = [math.exp(v - max(logits)) for v in logits]
        predicted = spec.LABELS[logits.index(max(logits))]
        result = data["lattice"][arm]
        if predicted != result["label"] or (
            arm == "nonlocal" and predicted != data["label"]
        ):
            raise ValueError("Band differs from the largest raw logit")
        row[arm + "_band"] = predicted
        for name, score, value in zip(spec.LABELS, exp, logits, strict=True):
            if not math.isclose(
                result["scores"][name], score / sum(exp), abs_tol=1e-10
            ):
                raise ValueError("Reported probability differs from centre softmax")
            row[arm + "_logit_" + name] = value
            row[arm + "_p_" + name] = score / sum(exp)
    row.update(
        far_attention=meta["last_layer_far_attention"],
        center_hidden_sha256=meta["center_hidden_sha256"],
        token_ids_sha256=meta["token_ids_sha256"],
        field_sha256=spec.digest(grid["cells"]),
        nonlocal_logits_sha256=data["model_scores_sha256"],
        both_arms_sha256=meta["logits_sha256"],
        model_ms=meta["elapsed_ms"],
        receipt_sha256=claimed,
    )
    return row


def check_comparison(rows, audit=None):
    """For selected distinct cities at one UTC instant with the same settings."""
    if len(rows) < 2:
        raise ValueError("A comparison needs two or more receipts")
    for key in ("at_utc", "weather_mode", "coupling", "device"):
        if len({r[key] for r in rows}) != 1:
            raise ValueError("Comparison conditions differ for " + key)
    for key in (
        "destination",
        "scan_id",
        "center_hidden_sha256",
        "token_ids_sha256",
        "nonlocal_logits_sha256",
    ):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError("Repeated value for " + key)
    if audit:
        scans = audit["scans"]
        for r in rows:
            ref = scans[r["destination"].split(",")[0]]
            if (
                r["scan_id"] == ref["inference"]["scan_id"]
                or r["nonlocal_logits_sha256"] != ref["nonlocal_logits_sha256"]
                or r["both_arms_sha256"] != ref["inference"]["logits_sha256"]
                or r["center_hidden_sha256"] != ref["inference"]["center_hidden_sha256"]
                or r["token_ids_sha256"] != ref["inference"]["token_ids_sha256"]
                or r["field_sha256"] != ref["field_sha256"]
            ):
                raise ValueError("Separate audit did not match " + r["destination"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "receipts",
        nargs="+",
        type=Path,
        help="JSON receipts or directories containing them",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Require unique city results at one common UTC time",
    )
    parser.add_argument(
        "--audit",
        type=Path,
        help="Additionally require bit-identical results from an independent audit on the same runtime",
    )
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    records = []
    for path in args.receipts:
        for file in sorted(path.glob("*.json")) if path.is_dir() else [path]:
            r = inspect(decode(file.read_bytes().removeprefix(b"\xef\xbb\xbf")))
            records.append(r)
            print(r["destination"], r["nonlocal_band"], r["nonlocal_logits_sha256"])
    if not records:
        parser.error("No receipts found")
    if args.compare or args.audit:
        check_comparison(
            records, json.loads(args.audit.read_bytes()) if args.audit else None
        )
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print("Verified", len(records), "receipts")
