"""Destination scanner with matched Monte Carlo controls and two fresh 7B passes."""

import os
import secrets
import time

import numpy as np

import route_estimator as estimator
from grid_spec import digest
from route_features import design, labels, route_inputs, summarize, wave
from route_map import POLICIES, build, corridor, thumbnail
from route_probe import KEYS
from route_quantum import entropy, evolve, shell
from route_world import EVENTS, draws, scenario

SCHEMA = "route-experiment-v2"


def prepare(ctx):
    """Deterministic 48 draws per route. No independent audit samples enter this stage."""
    world = int(digest(ctx)[:8], 16)
    maps, paths = build(ctx)
    channel = shell(ctx)
    vis = np.asarray(channel["visibility"])
    rows = []
    for name, ys in zip(POLICIES, paths, strict=True):
        path, (base, edges, km, _) = corridor(ctx, maps, ys)
        links, q = evolve(base, edges, vis)
        sample = draws(base, links, [world, 16], 48)
        margins, windows, events = summarize(sample)
        rows.append(
            {
                "base": base,
                "links": links,
                "vis": vis,
                "prob": np.array(q["probability"]),
                "events": events,
                "windows": windows,
                "margins": margins,
                "name": name,
                "terrain_rows": ys.tolist(),
                "km": round(float(km.sum()), 3),
                "path": path,
                "root": world,
            }
        )
    return {
        "context": ctx,
        "channel": channel,
        "terrain": thumbnail(maps),
        "rows": rows,
    }


def design_rows(rows):
    physical = np.stack(
        [route_inputs(r["base"], r["links"], r["vis"], r["prob"]) for r in rows]
    )
    batch = [
        np.stack([r[k] for r in rows])[:, None]
        for k in ("margins", "windows", "events")
    ]
    x, q, f = design(physical, *batch)
    return {"x": x[:, 0], "q": q[:, 0], "f": f[:, 0]}


def state(prob):
    prob = prob / prob.sum()
    return {
        "probability": prob.tolist(),
        "readout_bits": entropy(prob),
        "peak": int(prob.argmax()) + 1,
    }


def narrow(probe, sl):
    return {
        **probe,
        "passes": [
            {**p, **{k: p[k][sl] for k in ("inputs", "logits", "chosen")}}
            for p in probe["passes"]
        ],
    }


def scores(client, worlds, params):
    rows = [r for w in worlds for r in w["rows"]]
    features = design_rows(rows)
    payload = [{k: r[k].tolist() for k in KEYS} for r in rows]
    probe = client.route_probe(payload)
    results = estimator.score_all(features, params, probe)
    return results, probe


def forecast(client, contexts):
    """Batch shares prompt computation only. Each path owns one isolated suffix in each pass."""
    if not hasattr(client, "route_probe"):
        raise ValueError("Use a local Llama 2 worker")
    start = time.monotonic()
    params = estimator.bundle()
    worlds = [prepare(ctx) for ctx in contexts]
    predictions, probes = scores(client, worlds, params)
    results = []
    for i, w in enumerate(worlds):
        probe = narrow(probes, slice(i * 3, i * 3 + 3))
        paths = []
        for j, r in enumerate(w["rows"]):
            ix = i * 3 + j
            values = {
                key: round(float(y[ix]) * 100, 5)
                for key, y in predictions.items()
                if key != "experts"
            }
            score = values["score"]
            a, b = [p["chosen"][j] for p in probe["passes"]]
            events = r["events"]
            joint = np.minimum(events[:, a], events[:, b])
            signal = [r[k] for k in ("base", "links", "vis", "prob")]
            before = wave(*signal)[:, 0]
            after = wave(*signal, np.pi * events[:, a])[:, 0]
            pair = [
                {
                    "primary": EVENTS[a],
                    "secondary": EVENTS[b],
                    "section": 1 + k + int(joint[k : k + 8].argmax()),
                    "score": round(float(joint[k : k + 8].max()) * 100, 3),
                }
                for k in range(0, 32, 8)
            ]
            paths.append(
                dict(
                    **values,
                    name=r["name"],
                    km=r["km"],
                    path=r["path"],
                    terrain_rows=r["terrain_rows"],
                    band="Low"
                    if score < 100 / 3
                    else "Medium"
                    if score < 200 / 3
                    else "High",
                    hierarchy_scores=(100 * predictions["experts"][ix])
                    .round(5)
                    .tolist(),
                    event_peaks=(100 * events.max(0)).round(3).tolist(),
                    event_scores=(100 * events).round(3).tolist(),
                    programs=pair,
                    quantum=state(before),
                    feedback_quantum=state(after),
                    margins=r["margins"].tolist(),
                    signal_sha256=digest({k: r[k].tolist() for k in KEYS}),
                )
            )
        ctx = w["context"]
        result = {
            "schema": SCHEMA,
            "simulation_only": True,
            "actual_location": None,
            "observed_road_risk": None,
            "scenario_id": digest(ctx),
            "context": ctx,
            "event_order": EVENTS,
            "channel": w["channel"],
            "terrain": w["terrain"],
            "routes": paths,
            "dimensions": {"draws": 48, "qubits": 13, "amplitudes": 8192, "paths": 3},
            "inference": {
                "scan_id": secrets.token_hex(12),
                "heads_sha256": estimator.PIN,
                "probe": probe,
                "gate": params["gate"].tolist(),
                "batch_paths": 3 * len(worlds),
            },
            "batch_elapsed_ms": round(1000 * (time.monotonic() - start), 2),
        }
        result["receipt_sha256"] = digest(result)
        results.append(result)
    return results


def independent_audit(report, count=8192):
    """Run only after predictions have been finalized. Labels never enter scoring."""
    if report["schema"] != SCHEMA or report.get("receipt_sha256") != digest(
        {k: v for k, v in report.items() if k not in ("receipt_sha256", "audit")}
    ):
        raise ValueError("Invalid v2 forecast")
    world = prepare(report["context"])
    target = []
    for r, path in zip(world["rows"], report["routes"], strict=True):
        if r["name"] != path["name"] or r["margins"].tolist() != path["margins"]:
            raise RuntimeError("Scenario mismatch")
        sample = draws(r["base"], r["links"], [r["root"], 999], count)
        target.append(float(labels(sample)) * 100)
    return {
        "input_sha256": report["receipt_sha256"],
        "draws": count,
        "reference": target,
        "simulation_only": True,
    }


def scan(client, destination, *, origin=None, at=None, seed=42, audit=False):
    ctx = scenario(destination, origin or os.getenv("ROAD_ORIGIN"), at, seed)
    report = forecast(client, [ctx])[0]
    if audit:
        report["audit"] = independent_audit(report)
    return report


def summary(report):
    c = report["context"]
    lines = [
        "SIMULATION ONLY • No live location or crash estimate",
        f"A {c['path'][0]} ({c['origin_source']}) → B {c['destination']} {c['path'][-1]}",
        "0–100 · simulated chance of sustained two-event load ≥ 0.75",
    ]
    for i, r in enumerate(report["routes"]):
        lines.append(
            f"{r['name']}  {r['km']:.1f} km   {r['score']:.1f} / 100  {r['band']}"
        )
        lines.append(
            f"   Raw 48  {r['mc48']:.1f}   Equal weights  {r['no_llama']:.1f}   Smoother  {r['smooth']:.1f}"
        )
        if "audit" in report:
            lines.append(
                f"   Independent simulation  {report['audit']['reference'][i]:.1f}"
            )
        lines.extend(
            f"   §{t['section']:02d}  {t['primary']} + {t['secondary']}   {t['score']:.1f}"
            for t in r["programs"]
        )
    return "\n".join(lines)


def verify(report):
    """Recompute route inputs and scores using recorded logits. No 7B inference."""
    from live_client import require_backend
    from route_probe import check_probe

    info = report["inference"]
    params = estimator.bundle()
    ctx = report["context"]
    core = {k: v for k, v in report.items() if k not in ("receipt_sha256", "audit")}
    if (
        report["schema"] != SCHEMA
        or report["simulation_only"] is not True
        or report["actual_location"] is not None
        or report["observed_road_risk"] is not None
        or report["scenario_id"] != digest(ctx)
        or info["heads_sha256"] != estimator.PIN
        or info["gate"] != params["gate"].tolist()
        or digest(core) != report["receipt_sha256"]
    ):
        raise ValueError("Changed v2 report or model")
    probe = info["probe"]
    backend = require_backend(probe["backend"], "llama")
    world = prepare(ctx)
    rows = world["rows"]
    check_probe(probe, rows, backend["engine"])
    metrics = estimator.score_all(design_rows(rows), params, probe)
    result = []
    for i, (row, path) in enumerate(zip(rows, report["routes"], strict=True)):
        if (
            row["name"] != path["name"]
            or row["margins"].tolist() != path["margins"]
            or path["signal_sha256"] != digest({k: row[k].tolist() for k in KEYS})
            or not np.allclose(
                metrics["experts"][i] * 100,
                path["hierarchy_scores"],
                rtol=0,
                atol=0.0001,
            )
            or any(
                abs(path[k] - 100 * y[i]) > 0.0001
                for k, y in metrics.items()
                if k != "experts"
            )
        ):
            raise ValueError("Route evidence or score mismatch")
        result.append(
            {
                "name": path["name"],
                "score": path["score"],
                "mc48": path["mc48"],
                "selector_shift": round(path["score"] - path["no_llama"], 5),
            }
        )
    if "audit" in report:
        reference = independent_audit(report)
        if report["audit"] != reference:
            raise ValueError("Independent audit mismatch")
        for path, y in zip(result, reference["reference"], strict=True):
            path.update(reference=y, absolute_error=abs(path["score"] - y))
    return {
        "input_sha256": report["receipt_sha256"],
        "simulation_only": True,
        "provenance": "DERIVED from stored logits",
        "paths": result,
    }
