"""Freeze destination predictions before reading road surface observations.

Only public Finnish monitoring stations are used. No user position is requested.
The live model is queried once per generic scenario. Each scenario has identical
input at every station. This keeps the evaluation fast and avoids location logs.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

import lattice
import metar
from flow_model import DIGEST
from live_client import LABELS, Client, encode
from places import resolve

API = "https://tie.digitraffic.fi/api/weather/v1/"
AGENT = "road-review/research"
SURFACE_CODE = {1: 0, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 2, 8: 1, 9: 1}
SENSOR_ID = 27
INTERVAL = 25
SOURCE = "Fintraffic / Digitraffic, CC BY 4.0, modified"
PRIMARY = "destination"
CONDITIONS = "surface"
SEED = 214365
LIMIT = 32 * 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(route):
    if route not in ("stations", "stations/data", "sensors"):
        raise ValueError("Use a supported public bulk feed")
    req = urllib.request.Request(
        API + route,
        headers={
            "Accept-Encoding": "gzip",
            "Accept": "application/json",
            "Digitraffic-User": AGENT,
            "User-Agent": "road-review/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=25) as response:
        if not response.geturl().startswith(API):
            raise ValueError("Unrecognized feed origin")
        data = response.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("Response too large")
    if data[:2] == b"\x1f\x8b":
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
            data = gz.read(LIMIT + 1)
    if not 0 < len(data) <= LIMIT:
        raise ValueError("Response empty or too large")
    return json.loads(data), digest(data)


def save(path, record):
    """Refuse to overwrite a frozen series. Files have a detached SHA-256."""
    raw = encode(record) + b"\n"
    if path.suffix == ".gz":
        raw = gzip.compress(raw, mtime=0)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)
    checksum = digest(raw)
    with Path(str(path) + ".sha256").open("x", encoding="ascii") as f:
        f.write(checksum + "  " + path.name + "\n")
    print(path, checksum)
    return checksum


def load(path):
    data = path.read_bytes()
    if (
        len(data) > LIMIT
        or digest(data) != Path(str(path) + ".sha256").read_text().split()[0]
    ):
        raise ValueError("File or detached checksum is invalid")
    if path.suffix == ".gz":
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
            data = gz.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("Record is too large")
    return json.loads(data)


def templates(client):
    """Record the signed model table. No station or outcome enters this function."""
    status = client.status()
    forecasts = {"risk": [], "conditions": []}
    for scene in lattice.scenarios():
        result = client.predict(scene, "NAZA")
        if (
            result.get("flags")
            or result.get("label") not in LABELS
            or result["backend"] != status
        ):
            raise RuntimeError("Review or model change during prediction")
        for head, rows in forecasts.items():
            row = [result["answers"][head]["scores"][k] for k in LABELS]
            lattice.decision(np.array(row))
            rows.append(row)
    if client.status() != status:
        raise RuntimeError("Model changed during prediction")
    return {
        "checkpoint_sha256": status["sha256"],
        "device": status["device"],
        "base_sha256": status["base_sha256"],
        "flow_sha256": DIGEST,
        "templates_sha256": digest(encode(lattice.scenarios())),
        "predictions": forecasts,
    }


def band(view, name="nonlocal"):
    return [view[name]["scores"][k] for k in LABELS]


def forecast(place, now, model, stations=()):
    plan = lattice.field(place, now, [])
    risk = lattice.integrate(plan, model["risk"])
    surface = lattice.integrate(plan, model["conditions"])
    row = {
        PRIMARY: band(risk),
        "local": band(risk, "local"),
        CONDITIONS: band(surface),
        "surface_local": band(surface, "local"),
        "votes": risk["member_bands"].count(risk["nonlocal"]["label"]),
        "entropy": risk["risk_entropy_bits"],
        "weather_stations": len(stations),
    }
    if stations:
        weather = lattice.field(place, now, stations)
        row["airport"] = band(lattice.integrate(weather, model["risk"]))
        row["airport_surface"] = band(lattice.integrate(weather, model["conditions"]))
    return row


def predict(path, client, weather=None):
    if path.exists():
        raise ValueError("Use a fresh output path")
    sites, site_sha = fetch("stations")
    schema, schema_sha = fetch("sensors")
    definitions = next(s for s in schema["sensors"] if s["id"] == SENSOR_ID)
    if definitions["name"] != "KELI_1":
        raise ValueError("Unexpected pavement sensor")
    legend = {
        int(r["sensorValue"]): r["descriptionEn"]
        for r in definitions["sensorValueDescriptions"]
    }
    if legend != {
        0: "The sensor has a fault",
        1: "Dry",
        2: "Moist",
        3: "Wet",
        4: "Wet and salty",
        5: "Frost",
        6: "Snow",
        7: "Ice",
        8: "Probably moist and salty",
        9: "Slushy",
    }:
        raise ValueError("Pavement code meanings changed")
    stations = []
    weather_sha = None
    if weather:
        metar.refresh(weather)
        stations, weather_sha = metar.load_cache(weather)
    table = templates(client)
    start = datetime.now(UTC).replace(microsecond=0)
    rows = {}
    for f in sites["features"]:
        if f["properties"]["collectionStatus"] != "GATHERING":
            continue
        lon, lat = f["geometry"]["coordinates"][:2]
        if not (17 < lon < 33 and 58 < lat < 72):
            raise ValueError("Unexpected station coordinates")
        key = str(int(f["id"]))
        if key in rows:
            raise ValueError("Repeated station")
        place = resolve(f"{lat:.6f},{lon:.6f}")
        close = metar.nearby(stations, place, start)
        rows[key] = {
            "lat": lat,
            "lon": lon,
            **forecast(place, start, table["predictions"], close),
        }
    if not rows:
        raise ValueError("No usable stations")
    locked = datetime.now(UTC).replace(microsecond=0) + timedelta(seconds=1)
    record = {
        "schema": "road-surface-forecast-v1",
        "provenance": "DERIVED",
        "geometry": "IMPORTED",
        "conditions": "UNKNOWN",
        "traffic": "SIMULATED",
        "source": SOURCE,
        "collection": API + "stations",
        "places_sha256": site_sha,
        "legend_sha256": schema_sha,
        "legend": legend,
        "code_to_index": SURFACE_CODE,
        "sensor": SENSOR_ID,
        "classes": list(LABELS),
        "query_utc": start.isoformat(),
        "locked_utc": locked.isoformat(),
        "end_utc": (locked + timedelta(minutes=INTERVAL)).isoformat(),
        "secondary_airport_sha256": weather_sha,
        "model": table,
        "stations": rows,
    }
    save(path, record)
    print(
        "Frozen",
        len(rows),
        "destinations. Observe after",
        locked.isoformat(),
        "and before",
        record["end_utc"],
    )


def observe(predictions, path):
    """Archive the first snapshot once. Outcome values can never change predictions."""
    locked = load(predictions)
    t0 = datetime.fromisoformat(locked["locked_utc"])
    t1 = datetime.fromisoformat(locked["end_utc"])
    now = datetime.now(UTC)
    if not t0 + timedelta(minutes=10) <= now <= t1 or path.exists():
        raise ValueError("Use a new file during the declared observation window")
    snapshot, sha = fetch("stations/data")
    now = datetime.now(UTC)
    records = snapshot.get("stations", snapshot.get("weatherStations"))
    if not isinstance(records, list):
        # Retain the original public bulk response if its field names changed.
        save(
            path,
            {
                "bulk": snapshot,
                "source": SOURCE,
                "acquired": now.isoformat(),
                "sha256": sha,
                "forecast_sha256": digest(predictions.read_bytes()),
            },
        )
        return
    # A small extract sufficient to reapply every eligibility decision.
    rows = extract(records)
    save(
        path,
        {
            "observations": rows,
            "source": SOURCE,
            "acquired": now.isoformat(),
            "sha256": sha,
            "forecast_sha256": digest(predictions.read_bytes()),
            "provenance": "IMPORTED",
        },
    )


def extract(records):
    rows = []
    for event in records:
        code = str(event["id"])
        values = [
            {"value": v.get("value"), "measuredTime": v.get("measuredTime")}
            for v in event["sensorValues"]
            if v.get("id") == SENSOR_ID
        ]
        rows.append({"station": code, "values": values})
    return rows


def select(locked, observed):
    start = datetime.fromisoformat(locked["locked_utc"])
    end = min(
        datetime.fromisoformat(locked["end_utc"]),
        datetime.fromisoformat(observed["acquired"]),
    )
    matches = {}
    for row in observed["observations"]:
        matches.setdefault(row["station"], []).append(row["values"])
    used = []
    excluded = {}
    for station, record in locked["stations"].items():
        data = matches.get(station, [])
        try:
            if not data:
                reason = "no station"
            elif len(data) != 1 or len(data[0]) > 1:
                reason = "ambiguous"
            elif not data[0]:
                reason = "no sensor"
            else:
                event = data[0][0]
                stamp = datetime.fromisoformat(event["measuredTime"])
                value = event["value"]
                if stamp <= start:
                    reason = "pre-lock"
                elif stamp > end:
                    reason = "future"
                elif type(value) not in (float, int) or value not in SURFACE_CODE:
                    reason = "invalid or fault"
                else:
                    used.append((record, SURFACE_CODE[value]))
                    continue
        except (KeyError, ValueError, TypeError):
            reason = "invalid or fault"
        excluded[reason] = excluded.get(reason, 0) + 1
    return used, excluded


def bands(x):
    return (x.cumsum(axis=1) <= 0.5).sum(1)


def metrics(prob, truth):
    if len(truth) == 0:
        return None
    x = np.asarray(prob, float)
    if (
        x.shape != (len(truth), 3)
        or not np.isfinite(x).all()
        or (x < 0).any()
        or not np.allclose(x.sum(axis=1), 1)
    ):
        raise ValueError("Invalid score matrix")
    labels = bands(x)
    cm = np.zeros((3, 3), np.int64)
    np.add.at(cm, (truth, labels), 1)
    return {
        "count": len(labels),
        "accuracy": float(np.mean(labels == truth)),
        "mae": float(np.abs(labels - truth).mean()),
        "brier": float(((x - np.eye(3)[truth]) ** 2).sum(1).mean()),
        "predicted": cm.sum(0).tolist(),
        "confusion": cm.tolist(),
        "recall": [float(cm[i, i] / n) if n else None for i, n in enumerate(cm.sum(1))],
    }


def compare(predictions, outcomes):
    locked = load(predictions)
    observed = load(outcomes)
    if observed["forecast_sha256"] != digest(predictions.read_bytes()):
        raise ValueError("These outcomes were collected for a different forecast")
    matched, excluded = select(locked, observed)
    if not matched:
        raise ValueError("No eligible measurements")
    rows = [r for r, _ in matched]
    y = np.asarray([k for _, k in matched])
    scores = {
        k: np.asarray([r[k] for r in rows])
        for k in [PRIMARY, "local", CONDITIONS, "surface_local"]
    }
    scores["always_medium"] = np.tile([0.0, 1.0, 0.0], (len(y), 1))
    scores["pooled"] = np.tile(
        np.mean([r[PRIMARY] for r in locked["stations"].values()], axis=0), (len(y), 1)
    )
    baseline = scores[PRIMARY]
    unanimous = np.asarray([r["votes"] == 5 for r in rows])
    airport = np.asarray(["airport" in r for r in rows])
    blocks = [(math.floor(r["lat"]), math.floor(r["lon"] / 2)) for r in rows]
    ix = np.unique(blocks, axis=0, return_inverse=True)[1].reshape(-1)
    diff = np.abs(bands(baseline) - y) - np.abs(bands(scores["local"]) - y)
    num = np.bincount(ix, weights=diff)
    counts = np.bincount(ix)
    picks = np.random.default_rng(SEED).integers(len(num), size=(2000, len(num)))
    boot = num[picks].sum(1) / counts[picks].sum(1)
    matched_weather = {
        k: metrics(np.array([r[k] for r in rows if "airport" in r]), y[airport])
        for k in [PRIMARY, CONDITIONS, "airport", "airport_surface"]
    }
    return {
        "provenance": "DERIVED",
        "source": SOURCE,
        "forecast_sha256": observed["forecast_sha256"],
        "outcome_sha256": digest(outcomes.read_bytes()),
        "locked_utc": locked["locked_utc"],
        "download_utc": observed["acquired"],
        "registered": len(locked["stations"]),
        "eligible": len(y),
        "excluded": excluded,
        "classes": list(LABELS),
        "actual": np.bincount(y, minlength=3).tolist(),
        "comparison": {k: metrics(x, y) for k, x in scores.items()},
        "paired_mae_difference": float(diff.mean()),
        "blocks": len(num),
        "paired_interval": np.quantile(boot, [0.025, 0.975]).tolist(),
        "unanimous": metrics(baseline[unanimous], y[unanimous]),
        "split": metrics(baseline[~unanimous], y[~unanimous]),
        "same_airport_subset": matched_weather,
        "note": "Pavement sensor proxy only. No accident or location sensing accuracy.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict", "observe", "score"])
    parser.add_argument("predictions", type=Path)
    parser.add_argument("outcomes", type=Path, nargs="?")
    parser.add_argument("--weather-file", type=Path)
    args = parser.parse_args()
    if args.action == "predict":
        predict(args.predictions, Client(), args.weather_file)
    elif not args.outcomes:
        parser.error("Supply a separate outcomes path")
    elif args.action == "observe":
        observe(args.predictions, args.outcomes)
    else:
        print(
            json.dumps(
                compare(args.predictions, args.outcomes), indent=2, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
