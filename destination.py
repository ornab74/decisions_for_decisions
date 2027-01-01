"""One-destination simulation. Only generic scenario fields pass to the model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import zlib
from datetime import UTC, datetime
from pathlib import Path

import lattice
import metar
from live_client import LABELS, SOURCES, Client, encode, local_token
from places import resolve


def three_worlds(label):
    """Identical inputs, different outcomes. The fictional readout is not a predictor."""
    hidden = LABELS
    return {
        "ordinary_matches": sum(label == truth for truth in hidden),
        "worlds": len(hidden),
        "oracle_matches": len(hidden),
        "oracle_provenance": "ASSUMED-IMPOSSIBLE",
        "axiom": "perfect_hidden_state_access",
        "used_for_decision": False,
    }


def weather_at(place, now, weather, cache_path):
    if weather == "simulation":
        return [], None, "off"
    if weather not in ("cached", "refresh"):
        raise ValueError("Choose simulation, cached or refresh")
    try:
        if weather == "refresh":
            metar.refresh(cache_path)
        rows, sha = metar.load_cache(cache_path)
        selected = metar.nearby(rows, place, now)
        return selected, sha, ("recent" if selected else "no nearby recent report")
    except (OSError, ValueError, EOFError, csv.Error, zlib.error):
        return [], None, "weather unavailable"


def review(
    destination,
    predict,
    status,
    *,
    source="NAZA",
    weather="simulation",
    cache_path=None,
    now=None,
    coupling=0.85,
    progress=None,
    predict_many=None,
):
    """Marginalize over every template on one verified model instance."""
    if source not in SOURCES:
        raise ValueError("Unknown source")
    start = time.perf_counter()
    place = resolve(destination)
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("Time zone required")
    stations, weather_hash, coverage = weather_at(
        place, now, weather, cache_path or metar.CACHE
    )
    plan = lattice.field(place, now, stations, coupling)
    backend = status()
    all_scores = []
    scenes = lattice.scenarios()
    inference = None
    if predict_many is not None:
        results = predict_many(scenes, source=source, progress=progress)
        if len(results) != len(scenes):
            raise RuntimeError("Incomplete scenario batch")
        inference = results[0].get("inference")
        if (
            not inference
            or inference["layers"] != 32
            or inference["scenes"] != len(scenes)
            or any(row.get("inference") != inference for row in results)
        ):
            raise RuntimeError("Incomplete Llama inference receipt")
    else:
        results = (predict(scene) for scene in scenes)
    for n, result in enumerate(results, 1):
        if result["backend"] != backend:
            raise RuntimeError("Model changed. Run the destination again.")
        if result["label"] not in LABELS or result["flags"]:
            raise RuntimeError(
                "A simulated scene was withheld. No destination label issued."
            )
        all_scores.append(
            [result["answers"]["risk"]["scores"][label] for label in LABELS]
        )
        if progress and predict_many is None:
            progress(n, len(scenes))
    if status() != backend:
        raise RuntimeError("Model changed. Run the destination again.")
    view = lattice.integrate(plan, all_scores)
    choice = view["nonlocal"]["label"]
    out = {
        "schema": "destination-simulation-v1",
        "source": source,
        "label": choice,
        "simulation_only": True,
        "review_required": True,
        "provenance": "DERIVED",
        "destination": {
            "match": place.name,
            "resolution": place.resolution,
            "geonames_id": place.geo_id,
            "provenance": "IMPORTED",
        },
        "current_location": "UNKNOWN",
        "route": "UNKNOWN",
        "observed_road_risk": "UNKNOWN",
        "query_time_utc": now.astimezone(UTC).isoformat(timespec="seconds"),
        "weather": {
            "mode": weather,
            "status": coverage,
            "stations": stations,
            "snapshot_sha256": weather_hash,
            "provenance": "IMPORTED" if stations else "UNKNOWN",
        },
        "lattice": dict(view, provenance="SIMULATED"),
        "assumptions": "Synthetic approach cells and traffic. Conditions at the destination are unknown.",
        "scenario_count": len(scenes),
        "model_scores_sha256": hashlib.sha256(encode(all_scores)).hexdigest(),
        "control": three_worlds(choice),
        "backend": backend,
    }
    if inference:
        out["inference"] = inference
    out["receipt_sha256"] = hashlib.sha256(encode(out)).hexdigest()
    out["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return out


def via_client(client, destination, source="NAZA", **options):
    return review(
        destination,
        lambda scene: client.predict(scene, source),
        client.status,
        predict_many=getattr(client, "predict_many", None),
        source=source,
        **options,
    )


def summary(result):
    view = result["lattice"]
    wx = result["weather"]
    bands = "   ".join(f"{k} {view['nonlocal']['scores'][k]:.1%}" for k in LABELS)
    closest = wx["stations"][0] if wx["stations"] else None
    evidence = (
        f"Nearest report {closest['station']} at {closest['km']:.1f} km, {closest['age_min']:.0f} min old"
        if closest
        else f"Airport data {wx['status']}. Using synthetic priors."
    )
    execution = result.get("inference")
    detail = (
        [
            f"Llama 2 7B   /   {execution['layers']} layers   /   {execution['input_tokens']:,} tokens   /   scan {execution['scan_id']}"
        ]
        if execution
        else []
    )
    return "\n".join(
        (
            f"{result['destination']['match']}   /   {view['local_time']}",
            f"SIMULATED band   {result['label']}",
            f"Scenario mix   {bands}",
            f"Risk entropy   {view['risk_entropy_bits']:.3f} bits   /   {view['member_bands'].count(result['label'])} of 5 members match",
            f"{result['scenario_count']} scenarios on {result['backend']['device']}   /   {result['elapsed_ms'] / 1000:.2f} s",
            *detail,
            evidence,
            "Actual location, route and road risk UNKNOWN. Research only.",
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", nargs="?")
    p.add_argument("--source", choices=SOURCES, default="NAZA")
    p.add_argument("--key-file", type=Path)
    p.add_argument("--url")
    p.add_argument("--expect", choices=("h200", "llama"), default="llama")
    p.add_argument("--offline-model", choices=("h200",))
    p.add_argument("--base", type=Path)
    p.add_argument(
        "--weather", choices=("simulation", "cached", "refresh"), default="simulation"
    )
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    place = args.destination if args.destination is not None else input("Destination: ")
    options = {
        "weather": args.weather,
        "cache_path": args.snapshot,
        "source": args.source,
    }
    if args.offline_model:
        if args.weather == "refresh" or args.url:
            p.error("Offline mode cannot refresh weather or call a service")
        if (args.offline_model == "h200") != bool(args.base):
            p.error("Supply --base only for the h200 checkpoint")
        from contextlib import redirect_stdout

        from inference_service import Model

        with redirect_stdout(sys.stderr):
            model = Model(args.offline_model, args.base)
        result = review(
            place,
            model.classify,
            model.status,
            predict_many=model.predict_many,
            **options,
        )
    else:
        if args.base:
            p.error("--base needs --offline-model h200")
        result = via_client(
            Client(args.url, local_token(args.key_file), args.expect), place, **options
        )
    print(
        json.dumps(result, indent=2, allow_nan=False) if args.json else summary(result)
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
