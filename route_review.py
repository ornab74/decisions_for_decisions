"""Post-inference falsification lab. Never calls the LLM or serves scans."""

import json
import math
from pathlib import Path

import numpy as np

from grid_spec import digest
from route_lab import CODES, HEADS_SHA, predict, weights
from route_map import build, corridor
from route_quantum import entropy, evolve, shell
from route_world import EVENTS, burden, draws


def teleport(visibility, amplitude):
    """Transmit one synthetic pure qubit over a depolarized Bell pair, using two classical bits."""
    if not (0 <= amplitude <= 1 and 0 <= visibility <= 1):
        raise ValueError("Invalid qubit or visibility")
    ket = np.array([math.sqrt(1 - amplitude), 1j * math.sqrt(amplitude)])
    src = np.outer(ket, ket.conj())
    phi = np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2)
    pair = visibility * np.outer(phi, phi) + (1 - visibility) * np.eye(4) / 4
    state = np.kron(src, pair)
    eye = np.eye(2)
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    z = np.diag([1.0, -1.0])
    remote = np.zeros_like(src)
    corrected = np.zeros_like(src)
    for op in (eye, x, z, x @ z):
        bell = np.kron(eye, op) @ phi
        measure = np.kron(bell[None, :], eye)
        sub = measure @ state @ measure.T
        remote += sub
        corrected += op.T @ sub @ op
    return {
        "uncorrected_distance": float(np.linalg.norm(remote - 0.5 * eye)),
        "fidelity": float((ket.conj() @ corrected @ ket).real),
        "reconstructed_probability": float(corrected[1, 1].real),
    }


def information(prob, matrix):
    """Mutual information in a classical station-to-station transition."""
    p = np.asarray(prob)
    norm = matrix.sum(1, keepdims=True)
    conditional = np.where(norm > 0, matrix / np.maximum(norm, 1e-12), np.eye(len(p)))
    return entropy(p @ conditional) - sum(
        x * entropy(row) for x, row in zip(p, conditional, strict=True)
    )


def validate(report):
    data = report.copy()
    if data.pop("receipt_sha256", None) != digest(data):
        raise ValueError("Route digest mismatch")
    if (
        data["schema"] != "route-experiment-v1"
        or data["simulation_only"] is not True
        or data["actual_location"] is not None
        or data["observed_road_risk"] is not None
    ):
        raise ValueError("Missing simulation boundary")
    if data["inference"]["heads_sha256"] != HEADS_SHA or data["scenario_id"] != digest(
        data["context"]
    ):
        raise ValueError("Changed model or inputs")
    passes = data["inference"]["passes"]
    if len(passes) != 2 or len({p["inference"]["scan_id"] for p in passes}) != 2:
        raise ValueError("Expected a fresh two-pass scan")
    for arm in passes:
        s = arm["inference"]
        if (
            s["layers"] != 32
            or len(arm["decisions"]) != 4
            or len(arm["prompts"]) != 4
            or s["logits_sha256"] != digest(arm["logits"])
            or s["prompt_sha256"] != digest(arm["prompts"])
        ):
            raise ValueError("Incomplete inference")
        for decision, raw in zip(arm["decisions"], arm["logits"], strict=True):
            ids = [CODES.index(c) for c in decision["allowed"]]
            if (
                len(set(ids)) != 3
                or len(raw) != 6
                or decision["logits"] != raw
                or EVENTS[max(ids, key=raw.__getitem__)] != decision["event"]
            ):
                raise ValueError("Invalid Llama selection")
    for path in report["routes"]:
        for idx, t in enumerate(path["programs"]):
            a, b = [p["decisions"][idx]["event"] for p in passes]
            if a == b or (a, b) != (t["primary"], t["secondary"]):
                raise ValueError("Inconsistent classifier pair")


def review(report):
    if report.get("schema") == "route-experiment-v2":
        from route_v2 import verify

        return verify(report)
    validate(report)
    ctx = report["context"]
    maps, paths = build(ctx)
    seed = int(digest(ctx)[:8], 16)
    w = weights()
    radius = float(w["radius"]) * 100
    channels = {
        name: shell(ctx, **opts)["visibility"]
        for name, opts in [
            ("nominal", {}),
            ("gain_drift", {"drift": 0.25}),
            ("dropout", {"drop": True}),
            ("outlier", {"corrupt": True}),
        ]
    }
    outputs = []
    for path, r in zip(paths, report["routes"], strict=True):
        if path.tolist() != r["terrain_rows"]:
            raise ValueError("Map mismatch")
        _, (base, links, _, _) = corridor(ctx, maps, path)
        altered = {}
        for key, vis in channels.items():
            transport, q = evolve(base, links, vis)
            _, _, _, prior = predict(w, base, transport, seed)
            altered[key] = round(100 * prior, 3)
        if abs(altered["nominal"] - r["no_selector"]) > 0.005:
            raise ValueError("Control score mismatch")
        transport, q = evolve(base, links, channels["nominal"])
        p = np.array(q["probability"])
        f = np.array(r["feedback_quantum"]["probability"])
        shift = entropy((p + f) / 2) - 0.5 * (entropy(p) + entropy(f))

        # Paired stress tests after selection. Only one field is changed at a time.
        def outcome(matrix, transport=transport):
            return burden(draws(matrix, transport, [seed, 67], 512)) >= 0.75

        raw = outcome(base).astype(float)
        changes = {}
        for field, col in [
            ("demand", 1),
            ("wetness", 2),
            ("sight_loss", 3),
            ("merge", 5),
        ]:
            lower = base.copy()
            lower[:, col] *= 0.7
            diffs = outcome(lower) - raw
            changes[field] = {
                "delta_points": round(100 * float(diffs.mean()), 3),
                "paired_se_points": round(
                    100 * float(diffs.std(ddof=1) / math.sqrt(len(diffs))), 3
                ),
            }
        state = teleport(float(np.mean(channels["nominal"])), r["score"] / 100)
        interval = [
            max(0, r["no_selector"] - radius),
            min(100, r["no_selector"] + radius),
        ]
        outputs.append(
            {
                "name": r["name"],
                "shift_js_bits": shift,
                "station_information_bits": information(p, transport),
                "no_selector_channel_tests": altered,
                "paired_30pct_reduction": changes,
                "teleportation": state,
                "no_selector_interval": interval,
            }
        )
    order = sorted(outputs, key=lambda r: r["no_selector_interval"][0])
    return {
        "input_sha256": report["receipt_sha256"],
        "provenance": "DERIVED",
        "simulation_only": True,
        "selector_entropy_bits": [
            [entropy(d["conditional_softmax"]) for d in p["decisions"]]
            for p in report["inference"]["passes"]
        ],
        "control_intervals_overlap": order[0]["no_selector_interval"][1]
        >= order[1]["no_selector_interval"][0],
        "paths": outputs,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            review(json.loads(args.receipt.read_text())), allow_nan=False, indent=2
        )
    )
