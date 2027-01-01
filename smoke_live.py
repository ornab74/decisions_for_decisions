"""Repeated, sequential live inference checks over the bundled simulated examples."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from live_client import SOURCES, Client, local_token, unpack

ROOT = Path(__file__).resolve().parent


def cases():
    entries = [
        unpack(json.loads(s))[1] for s in (ROOT / "scenes.txt").read_text().splitlines()
    ]
    entries.append(
        unpack(json.loads((ROOT / "examples/incomplete.json").read_text()))[1]
    )
    return list(zip(entries, ("Low", "Medium", "High", None), strict=True))


def summary(values):
    return {
        "min": min(values),
        "median": round(statistics.median(values), 2),
        "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1],
        "max": max(values),
    }


def measure(client, rounds):
    before = client.status()
    records = []
    examples = cases()
    for _ in range(rounds):
        for source in SOURCES:
            for scene, expected in examples:
                start = time.perf_counter()
                result = client.predict(scene, source)
                elapsed = round(1000 * (time.perf_counter() - start), 2)
                if result["backend"] != before:
                    raise RuntimeError("Backend changed during the checks")
                if result["label"] != expected or (
                    expected is None
                    and "unverified sensor notes" not in result["flags"]
                ):
                    raise RuntimeError(
                        f"Mismatch for {source} in {expected or 'review'} example"
                    )
                records.append(
                    {
                        "source": source,
                        "expected": expected,
                        "label": result["label"],
                        "action": result["action"],
                        "model_ms": result["inference_ms"],
                        "roundtrip_ms": elapsed,
                    }
                )
    if client.status() != before:
        raise RuntimeError("Model service changed during the run")
    return {
        "device": before["device"],
        "checkpoint_sha256": before["sha256"],
        "base_sha256": before["base_sha256"],
        "same_instance": True,
        "sequential": True,
        "scenario_source": "SIMULATED",
        "rounds": rounds,
        "checks": len(records),
        "model_ms": summary([r["model_ms"] for r in records]),
        "roundtrip_ms": summary([r["roundtrip_ms"] for r in records]),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--url")
    parser.add_argument("--expect", default="h200", choices=("h200", "llama", "cpu"))
    parser.add_argument("--rounds", type=int, choices=range(1, 11), default=1)
    args = parser.parse_args()
    client = Client(args.url, local_token(args.key_file), args.expect)
    print(json.dumps(measure(client, args.rounds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
