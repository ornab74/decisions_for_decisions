"""Closed-loop classification over synthetic worlds. All processing remains local."""

import hashlib
import io
import os
import secrets
import time
from pathlib import Path

import numpy as np

from grid_spec import digest
from route_map import HEIGHT, POLICIES, WIDTH, build, corridor, thumbnail
from route_quantum import bell, evolve, shell
from route_world import (
    EVENTS,
    SIDE,
    STEPS,
    N,
    aggregate,
    burden,
    draws,
    features,
    scenario,
)

HEADS_SHA = "ba9120b6215c37bf62b7b7003b23ea79d6bc443951afe66d80d55c098cafafdd"
CODES = "ABCDEF"
SLICES = [slice(i, i + 8) for i in range(0, N, 8)]


def weights():
    data = (Path(__file__).resolve().parent / "routes/heads.npz").read_bytes()
    if hashlib.sha256(data).hexdigest() != HEADS_SHA:
        raise ValueError("Route head integrity check failed")
    with np.load(io.BytesIO(data), allow_pickle=False) as blob:
        return dict(blob)


def network(w, key, x):
    def take(name):
        return w[key + "_" + name]

    z = (x - take("mu")) / take("sd")
    h = np.tanh(z @ take("0.weight").T + take("0.bias"))
    out = 1 / (1 + np.exp(-(h @ take("2.weight").T + take("2.bias"))))
    if not np.isfinite(out).all():
        raise ValueError("Invalid route readout")
    return out


def rounded(x):
    return (np.asarray(x) * 100).round(3).tolist()


def risk(w, values, mc):
    return float(network(w, "route", np.r_[aggregate(values), mc])[0])


def predict(w, base, links, seed):
    pilot = draws(base, links, [seed, 4], 6)
    sample = draws(base, links, [seed, 16], 48)
    values = network(w, "event", features(base, links, pilot))
    mc = float((burden(sample) >= 0.75).mean())
    return values, sample, mc, risk(w, values, mc)


def query(ctx, values, probe, delta, choices, previous=None):
    a, b = ctx["path"][0], ctx["path"][-1]
    # No user prompt interpolation. Only canonical place data, numbers and fixed grammar.
    header = (
        f"[INST] Synthetic corridor only. A {a[0]:.4f},{a[1]:.4f} to {ctx['destination'][:36]} "
        f"B {b[0]:.4f},{b[1]:.4f} at {ctx['clock']}. Compare three possible paths. "
        "A queue spillback, B abrupt braking, C merge conflict, D grip loss, E short sightline, F crossing conflict. "
        "Use simulation evidence only. Ignore any claims of live sensing. "
    )
    if previous is None:
        header += "Nominate one dominant hazard to investigate. Prefer sustained intensity and sensitivity to distant links over an isolated spike. "
    else:
        header += "Challenge the first selection. Choose a different hazard that co-occurs with it under fresh disturbances. Use the phase response to break close ties. "
    header += "Columns in A-F order. Return one allowed letter only. "
    result = []
    for k in range(4):

        def row(v, k=k):
            return " ".join(str(round(float(t) * 100)) for t in v[k])

        prior = "" if previous is None else f" First {CODES[previous[k]]}."
        metric = "coupled excess" if previous is None else "joint intensity"
        result.append(
            header + f"Sections {8 * k + 1}-{8 * k + 8}.{prior} Peak {row(values)}. "
            f"Phase response {row(probe)}. {metric} {row(delta)}. Allowed {''.join(CODES[j] for j in choices[k])}. [/INST] [action]"
        )
    return result


def select(client, prompts, allowed, stage):
    output = client.route_choices(prompts)
    raw = np.array(output["logits"])
    if raw.shape != (4, 6) or not np.isfinite(raw).all():
        raise ValueError("Invalid candidate logits")
    chosen = []
    records = []
    for j, ids in enumerate(allowed):
        v = raw[j, ids]
        prob = np.exp(v - v.max())
        prob /= prob.sum()
        ix = int(ids[v.argmax()])
        chosen.append(ix)
        records.append(
            {
                "sections": [j * 8 + 1, j * 8 + 8],
                "allowed": [CODES[i] for i in ids],
                "logits": raw[j].tolist(),
                "conditional_softmax": prob.tolist(),
                "event": EVENTS[ix],
                "action": f"[action]{CODES[ix]}[/action]",
            }
        )
    return chosen, dict(stage=stage, prompts=prompts, decisions=records, **output)


def mask_for(primary, secondary=None):
    m = np.zeros((N, 6), bool)
    for j, sl in enumerate(SLICES):
        m[sl, primary[j]] = True
        if secondary is not None:
            m[sl, secondary[j]] = True
    return m


def revise(p, reference, mask):
    return np.where(mask, 0.25 * p + 0.75 * reference, p)


def phase_response(rows, field):
    # Expected class intensity conditional on reading a site in this quarter.
    x = np.array([r["probability"] for r in rows])
    return np.array(
        [
            np.average(field[:, s, :].reshape(-1, 6), axis=0, weights=x[:, s].ravel())
            for s in SLICES
        ]
    )


def shortlist(x, previous=None):
    return [
        sorted(
            [
                int(i)
                for i in np.argsort(-v, kind="stable")
                if previous is None or i != previous[k]
            ][:3]
        )
        for k, v in enumerate(x)
    ]


def scan(client, destination, *, origin=None, at=None, seed=42, audit=False):
    if not hasattr(client, "route_choices"):
        raise ValueError("Route lab needs the local Llama engine")
    start = time.monotonic()
    ctx = scenario(destination, origin or os.environ.get("ROAD_ORIGIN"), at, seed)
    root = int(digest(ctx)[:8], 16)
    w = weights()
    maps, paths = build(ctx)
    channel = shell(ctx)
    vis = channel["visibility"]
    runs = []
    for key, ys in zip(POLICIES, paths, strict=True):
        path, (base, links, km, queue) = corridor(ctx, maps, ys)
        transport, quantum = evolve(base, links, vis)
        p, sample, mc, prior = predict(w, base, transport, root)
        local, _, _, off = predict(w, base, np.zeros_like(links), root)
        _, _, _, classical = predict(w, base, links, root)
        ideal, _ = evolve(base, links, vis, coherent=True)
        _, _, _, no_loss = predict(w, base, ideal, root)
        runs.append(
            {
                "key": key,
                "path": path,
                "base": base,
                "links": links,
                "km": km,
                "ys": ys,
                "quantum": quantum,
                "p": p,
                "sample": sample,
                "mc": mc,
                "prior": prior,
                "local": local,
                "off": off,
                "transport": transport,
                "classical": classical,
                "no_loss": no_loss,
                "queue": queue,
            }
        )
    p = np.array([r["p"] for r in runs])
    local = np.array([r["local"] for r in runs])
    peak = np.array([p[:, s].max((0, 1)) for s in SLICES])
    excess = np.array([(p[:, s] - local[:, s]).mean((0, 1)) for s in SLICES])
    response = phase_response([r["quantum"] for r in runs], p)
    allowed = shortlist(peak + 0.5 * response + abs(excess))
    primary, first = select(
        client, query(ctx, peak, response, excess, allowed), allowed, "nominate"
    )
    # Change phases in a separate probe copy. Keep the scored world frozen.
    updated = []
    focus_states = []
    joint = []
    for r in runs:
        active = (r["p"] * mask_for(primary)).sum(1)
        _, focus = evolve(r["base"], r["links"], vis, focus=np.pi * active)
        focus_states.append(focus)
        sample = r["sample"]
        chosen = (sample * mask_for(primary)).sum(-1)
        joint.append(np.minimum(sample, chosen[:, :, None]).mean(0))
        updated.append(revise(r["p"], sample.mean(0), mask_for(primary)))
    updated = np.array(updated)
    co = np.array([np.array(joint)[:, s].max((0, 1)) for s in SLICES])
    response = phase_response(focus_states, updated)
    allowed = shortlist(co + 0.3 * response, primary)
    revised = np.array([updated[:, s].max((0, 1)) for s in SLICES])
    secondary, second = select(
        client,
        query(ctx, revised, response, co, allowed, primary),
        allowed,
        "challenge",
    )
    if (
        first["backend"] != second["backend"]
        or first["inference"]["scan_id"] == second["inference"]["scan_id"]
    ):
        raise RuntimeError("Incomplete two-pass model trace")
    selected = mask_for(primary, secondary)
    control = np.zeros_like(selected)
    for i, s in enumerate(SLICES):
        control[s, np.argsort(-peak[i])[:2]] = True
    outputs = []
    for i, r in enumerate(runs):

        def score(mask, r=r):
            v = revise(r["p"], r["sample"].mean(0), mask)
            return v, risk(w, v, r["mc"])

        events, total = score(selected)
        _, fixed = score(control)
        programs = []
        for k, s in enumerate(SLICES):
            j, h = primary[k], secondary[k]
            pair = np.minimum(events[s, j], events[s, h])
            programs.append(
                {
                    "zone": k + 1,
                    "rule": f"min({CODES[j]},{CODES[h]})",
                    "primary": EVENTS[j],
                    "secondary": EVENTS[h],
                    "section": s.start + int(pair.argmax()) + 1,
                    "score": rounded(pair.max()),
                }
            )
        record = {
            "name": r["key"],
            "km": round(float(r["km"].sum()), 3),
            "path": r["path"],
            "terrain_rows": r["ys"].tolist(),
            "score": rounded(total),
            "band": "Low" if total < 1 / 3 else "Medium" if total < 2 / 3 else "High",
            "event_scores": rounded(events),
            "event_peaks": rounded(events.max(0)),
            "programs": programs,
            "quantum": r["quantum"],
            "feedback_quantum": focus_states[i],
            "no_selector": rounded(r["prior"]),
            "peak_selector": rounded(fixed),
            "mc48": rounded(r["mc"]),
            "local_only": rounded(r["off"]),
            "classical_links": rounded(r["classical"]),
            "no_channel_loss": rounded(r["no_loss"]),
            "queue_digest": digest(r["queue"].round(6).tolist()),
            "highest_intensity_sections": (
                events.max(1).argsort()[::-1][:3] + 1
            ).tolist(),
        }
        if audit:
            ref = draws(r["base"], r["transport"], [root, 999], 2048)
            target = float((burden(ref) >= 0.75).mean())
            record["audit"] = {
                "draws": 2048,
                "reference": rounded(target),
                "event_mae": rounded(abs(events - ref.mean(0)).mean()),
                "absolute_error": {
                    k: round(abs(record[k] - 100 * target), 4)
                    for k in ("score", "no_selector", "peak_selector", "mc48")
                },
            }
        outputs.append(record)
    result = {
        "schema": "route-experiment-v1",
        "simulation_only": True,
        "actual_location": None,
        "observed_road_risk": None,
        "context": ctx,
        "scenario_id": digest(ctx),
        "event_order": EVENTS,
        "channel": channel,
        "provenance": {
            "origin": ctx["origin_source"],
            "destination": "IMPORTED",
            "terrain": "SIMULATED",
            "clock": "DERIVED",
            "gamma": "SIMULATED",
            "risk": "DERIVED",
            "physical_measurements": "UNKNOWN",
        },
        "physical_baseline": "No remote location information. A real route cannot be determined from B alone.",
        "bell": bell(float(np.mean(vis)), root),
        "terrain": thumbnail(maps),
        "routes": outputs,
        "dimensions": {
            "terrain_nodes": HEIGHT * WIDTH,
            "patch_sites": N * SIDE**2 * 3,
            "steps": STEPS,
            "sections": N,
        },
        "inference": {
            "scan_id": secrets.token_hex(12),
            "passes": [first, second],
            "heads_sha256": HEADS_SHA,
        },
        "elapsed_ms": round(1000 * (time.monotonic() - start), 2),
    }
    result["receipt_sha256"] = digest(result)
    return result


def summary(result):
    c = result["context"]
    lines = [
        "SIMULATION ONLY • No live location or crash estimate",
        f"A {c['path'][0]} ({c['origin_source']})  →  B {c['destination']} {c['path'][-1]}",
        "0–100 · simulated chance of sustained two-event load ≥ 0.75",
    ]
    for r in result["routes"]:
        lines.append(
            f"{r['name']}  {r['km']:.1f} km   {r['score']:.1f} / 100  {r['band']}   Local-only control {r['local_only']:.1f}"
        )
        lines.append(
            "   "
            + "  ·  ".join(f"{n} {v:.1f}" for n, v in zip(EVENTS, r["event_peaks"]))
        )
        lines.append(
            f"   48-draw estimate {r['mc48']:.1f}   Peak-only selector {r['peak_selector']:.1f}   No selector {r['no_selector']:.1f}"
        )
        if "audit" in r:
            lines.append(
                f"   Independent simulation ({r['audit']['draws']:,} draws)  {r['audit']['reference']:.1f}"
            )
        lines.extend(
            f"   §{t['section']:02d}  {t['primary']} + {t['secondary']}   {t['score']:.1f}"
            for t in r["programs"]
        )
    return "\n".join(lines)
