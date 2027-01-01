"""One-character coordinate intervention against the signed loopback worker.

Both inputs are computed here. No archived receipt or reference score is read.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import city_grid
import grid_spec as spec
import places
from live_client import Client


def paired_inputs():
    when = datetime(2027, 1, 1, 6, 30, tzinfo=UTC)
    base = city_grid.prepare(places.resolve("London, UK"), when, [])[0]
    probe = {**base, "lat": round(base["lat"] + 0.01, 5)}
    p, q = spec.prefix(base), spec.prefix(probe)
    if len(p) != len(q) or sum(a != b for a, b in zip(p, q, strict=True)) != 1:
        raise ValueError("The comparison must change exactly one character")
    return base, probe


def compare(client):
    outputs = []
    backend = client.status()
    for grid in paired_inputs():
        print("Running", spec.prefix(grid), file=sys.stderr, flush=True)
        result = client.predict_grid(grid, source="NAZA")
        if backend["instance"] != result["backend"]["instance"]:
            raise RuntimeError("The model service restarted during the probe")
        spec.require_result(result, grid)
        meta, logits = result["inference"], result["logits"]
        view = spec.interpret(logits)
        outputs.append(
            {
                "prefix": spec.prefix(grid),
                "field_sha256": spec.digest(grid["cells"]),
                "inference": meta,
                "nonlocal_logits_sha256": spec.digest(logits["nonlocal"]),
                "center_logits": logits["nonlocal"][spec.CENTER],
                "prediction": view["nonlocal"],
            }
        )
        print(outputs[-1]["center_logits"], file=sys.stderr, flush=True)
    a, b = outputs
    x, y = a["inference"], b["inference"]
    if (
        a["field_sha256"] != b["field_sha256"]
        or x["text_tokens"] != y["text_tokens"]
        or x["token_ids_sha256"] == y["token_ids_sha256"]
        or x["scan_id"] == y["scan_id"]
    ):
        raise RuntimeError("Input or execution control failed")
    return {
        "purpose": "One digit in the latitude changes. The simulated field is deliberately fixed. This tests input sensitivity only.",
        "class_order": list(spec.LABELS),
        "latitude_shift_degrees": 0.01,
        "changed_center_state": x["center_hidden_sha256"] != y["center_hidden_sha256"],
        "changed_center_logits": a["center_logits"] != b["center_logits"],
        "reference": a,
        "perturbation": b,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = compare(Client(expected="llama"))
    body = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(body + "\n", encoding="utf-8")
    else:
        print(body)
