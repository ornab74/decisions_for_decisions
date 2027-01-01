"""Run the full model before opening the independent H200 reference for comparison."""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import destination
import lattice
from live_client import LABELS, encode
from local_engine import LocalClient
from smoke_live import cases
from weights import verify_file

CLOCK = "2027-01-01T03:57:00+00:00"


def compare(rows, trip, examples):
    """These comparisons are post-run tests. No app code imports this script."""
    path = ROOT / "results/seattle.json"
    verify_file("results/seattle.json", path)
    reference = json.loads(path.read_bytes())
    model = reference["model"]
    if (
        len(rows) != 28
        or trip["backend"]["kind"] != "llama"
        or trip["query_time_utc"] != reference["utc"]
        or model["templates_sha256"]
        != hashlib.sha256(encode(lattice.scenarios())).hexdigest()
        or trip["backend"]["sha256"] != model["checkpoint_sha256"]
        or trip["backend"]["base_sha256"] != model["base_sha256"]
    ):
        raise RuntimeError("Unexpected model or scenario suite")
    stats = [rows[0]["inference"], trip["inference"], examples[0]["inference"]]
    if len({s["scan_id"] for s in stats}) != 3 or any(s["layers"] != 32 for s in stats):
        raise RuntimeError("Expected three distinct full executions")
    if [s["scenes"] for s in stats] != [28, 28, 4]:
        raise RuntimeError("Unexpected scan sizes")
    comparisons = {}
    for question in ("risk", "conditions"):
        scores = [[r["answers"][question]["scores"][k] for k in LABELS] for r in rows]
        expected = model["predictions"][question]
        changes = [
            abs(x - y)
            for a, b in zip(scores, expected, strict=True)
            for x, y in zip(a, b, strict=True)
        ]
        comparisons[question] = {
            "equal_top_choices": sum(
                a.index(max(a)) == b.index(max(b))
                for a, b in zip(scores, expected, strict=True)
            ),
            "max_absolute_score_delta": max(changes),
            "mean_absolute_score_delta": sum(changes) / len(changes),
            "local_scores_sha256": hashlib.sha256(encode(scores)).hexdigest(),
        }
    bands = [r["label"] for r in examples]
    if bands != [label for _, label in cases()] or any(r["flags"] for r in rows):
        raise RuntimeError("Unexpected scene labels or abstentions")
    return {
        "purpose": "Local classifier equivalence to the original H200. Simulated scenes only.",
        "backend": trip["backend"],
        "executions": stats,
        "comparison": comparisons,
        "risk_score_bytes_equal_across_local_passes": trip["model_scores_sha256"]
        == comparisons["risk"]["local_scores_sha256"],
        "example_labels": bands,
        "seattle_at_reference_time": {
            "query_time_utc": trip["query_time_utc"],
            "local": trip["lattice"]["nonlocal"],
            "reference": reference["expected"],
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = p.parse_args()

    def progress(stage, n, total):
        if n in (0, total) or n % 8 == 0:
            print(stage, n, "/", total, file=sys.stderr, flush=True)

    client = LocalClient(args.models, args.device, progress)
    try:
        rows = client.predict_many(lattice.scenarios())
        trip = destination.via_client(
            client, "Seattle, WA", now=datetime.fromisoformat(CLOCK)
        )
        examples = client.predict_many([s for s, _ in cases()])
    finally:
        client.close()
    report = compare(rows, trip, examples)
    print(json.dumps(report, indent=2, allow_nan=False))
    if any(v["equal_top_choices"] != 28 for v in report["comparison"].values()):
        raise SystemExit("Some local choices differ from the H200 reference")


if __name__ == "__main__":
    main()
