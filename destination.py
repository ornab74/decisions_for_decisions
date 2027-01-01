"""Simulated destination queues with location-aware Llama grid attention."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import zlib
from datetime import UTC, datetime
from pathlib import Path

import city_grid
import grid_spec
import metar
from live_client import LABELS, SOURCES, Client, encode, local_token, require_backend
from places import resolve
from weights import FILES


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
    predict_grid,
    status,
    *,
    source="NAZA",
    weather="simulation",
    cache_path=None,
    now=None,
    coupling=grid_spec.DEFAULT_COUPLING,
    progress=None,
):
    """Run the destination and its near-only ablation through one verified model."""
    if source not in SOURCES:
        raise ValueError("Unknown source")
    start = time.perf_counter()
    place = resolve(destination)
    now = now or datetime.now(UTC)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Time zone required")
    if not grid_spec.number(coupling, 0, 2):
        raise ValueError("Coupling must be between 0 and 2")
    backend = status()
    if (
        not callable(predict_grid)
        or backend.get("grid_protocol") != grid_spec.OUTPUT
        or backend.get("kind") != "llama"
    ):
        raise RuntimeError(
            "Destination requires a local Road review 3 Llama grid engine. Update the app and restart the service."
        )
    require_backend(backend, "llama")
    if backend.get("spatial_head_sha256") != FILES["spatial/head.npz"][1]:
        raise RuntimeError("Unexpected spatial checkpoint")
    stations, weather_hash, coverage = weather_at(
        place, now, weather, cache_path or metar.CACHE
    )
    grid, view = city_grid.prepare(place, now, stations, coupling)
    signature = grid_spec.digest(grid)
    result = predict_grid(grid, source=source, progress=progress)
    grid_spec.require_result(result, grid)
    info = result["inference"]
    if (
        result.get("backend") != backend
        or status() != backend
        or result.get("source") != source
        or info["device"] != backend.get("engine")
        or info["input_sha256"] != signature
    ):
        raise RuntimeError("Grid, model or scanner changed during inference")
    raw = result["logits"]
    view.update(
        grid_spec.interpret(raw),
        provenance="SIMULATED",
        strongest_far=grid_spec.strongest_far(info),
    )
    label = view["nonlocal"]["label"]
    out = {
        "schema": "destination-grid-v2",
        "source": source,
        "label": label,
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
        "lattice": view,
        "site_count": grid_spec.SITES,
        "assumptions": "Six-minute queue simulation. No live road or traffic measurements.",
        "decision_rule": "argmax of the nonlocal centre logits",
        "class_order": list(LABELS),
        "center_index": grid_spec.CENTER,
        "model_input": grid,
        "model_logits": raw,
        "model_scores_sha256": grid_spec.digest(raw["nonlocal"]),
        "control": three_worlds(label),
        "backend": backend,
        "inference": info,
    }
    out["receipt_sha256"] = hashlib.sha256(encode(out)).hexdigest()
    out["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return out


def via_client(client, destination, source="NAZA", **options):
    return review(
        destination,
        getattr(client, "predict_grid", None),
        client.status,
        source=source,
        **options,
    )


def summary(result):
    view = result["lattice"]
    wx = result["weather"]
    run = result["inference"]
    bands = "   ".join(f"{k} {view['nonlocal']['scores'][k]:.1%}" for k in LABELS)
    logits = "   ".join(
        f"{n:+.5f}" for n in result["model_logits"]["nonlocal"][grid_spec.CENTER]
    )
    closest = wx["stations"][0] if wx["stations"] else None
    evidence = (
        f"Nearest report {closest['station']} at {closest['km']:.1f} km, {closest['age_min']:.0f} min old"
        if closest
        else f"Airport data {wx['status']}. Using simulated conditions."
    )
    return "\n".join(
        (
            f"{result['destination']['match']}   /   {view['local_time']}",
            f"SIMULATED band   {result['label']}",
            f"Six-minute queue scores   {bands}",
            f"Centre logits   {logits}",
            f"Nearby edges only   {view['local']['label']}   /   Max change {100 * view['center_delta']:.2f} points",
            f"{result['site_count']} cells on {result['backend']['device']}   /   {result['elapsed_ms'] / 1000:.2f} s",
            f"Llama 2 7B   /   {run['layers']} layers   /   {run['input_tokens']:,} tokens   /   scan {run['scan_id']}",
            f"Raw logits SHA-256   {result['model_scores_sha256']}",
            evidence,
            "Actual location, route and road risk UNKNOWN. Research only.",
        )
    )


def save_receipt(report, folder):
    """Opt-in local receipt. Contains coordinates and simulated inputs."""
    scan_id = report["inference"]["scan_id"]
    if not re.fullmatch(r"[a-f0-9]{24}", scan_id):
        raise ValueError("Invalid scan ID")
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / (scan_id + ".json")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        temp = Path(f.name)
        f.write(encode(report) + b"\n")
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def clock_arg(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("Supply an ISO timestamp with a UTC offset")
    return parsed


def add_simulation_options(parser):
    parser.add_argument(
        "--at",
        type=clock_arg,
        help="Simulation clock with a UTC offset, e.g. 2027-01-01T06:30Z",
    )
    parser.add_argument(
        "--coupling",
        type=float,
        default=grid_spec.DEFAULT_COUPLING,
        help="Distant edge strength from 0 through 2. Use 0 for the null control.",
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
    add_simulation_options(p)
    args = p.parse_args()
    place = args.destination if args.destination is not None else input("Destination: ")
    options = {
        "weather": args.weather,
        "cache_path": args.snapshot,
        "source": args.source,
        "now": args.at,
        "coupling": args.coupling,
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
        result = via_client(model, place, **options)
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
