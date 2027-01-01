"""Recalculate every locked prediction and the pavement study without network access."""

import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

import field_test
import historical_v1 as local_engine
import metar
from places import resolve

RESULTS = Path(__file__).resolve().parent / "results"
TOLERANCE = 2e-6


def check():
    forecasts = RESULTS / "field-forecasts.json.gz"
    readings = RESULTS / "field-observations.json.gz"
    before = field_test.load(forecasts)
    observations = field_test.load(readings)
    rows, sha = metar.load_cache(RESULTS / "field-airports.csv.gz")
    if sha != before["secondary_airport_sha256"]:
        raise ValueError("Wrong pre-lock airport snapshot")
    table = local_engine.data()[2]["model"]
    if before["model"] != table:
        raise ValueError("Field model differs from the Seattle release")
    time = datetime.fromisoformat(before["query_utc"])
    max_error = 0.0
    distributions = 0
    for station_id, record in before["stations"].items():
        place = resolve(f"{record['lat']:.6f},{record['lon']:.6f}")
        weather = metar.nearby(rows, place, time)
        recomputed = field_test.forecast(place, time, table["predictions"], weather)
        if recomputed.keys() != record.keys() - {"lat", "lon"}:
            raise ValueError("Missing or extra field")
        for key, value in recomputed.items():
            expected = record[key]
            if isinstance(value, list):
                distributions += 1
                a, b = np.array([value, expected])
                if field_test.bands(a[None])[0] != field_test.bands(b[None])[0]:
                    raise ValueError(f"Band changed at station {station_id}")
                error = float(np.abs(a - b).max())
            else:
                error = abs(value - expected)
            if not error <= TOLERANCE:
                raise ValueError(f"Mismatch in {key} at station {station_id}")
            max_error = max(max_error, error)
    score = field_test.compare(forecasts, readings)
    if score != json.loads((RESULTS / "field-scores.json").read_bytes()):
        raise ValueError("Published outcomes did not reproduce")
    matched, _ = field_test.select(before, observations)
    stations = {id(v): k for k, v in before["stations"].items()}
    samples = {
        v["station"]: v["values"][0]
        for v in observations["observations"]
        if len(v["values"]) == 1
    }
    eligible = [samples[stations[id(v)]] for v, _ in matched]
    shares = np.array([v["destination"] for v, _ in matched])
    return {
        "registered": len(before["stations"]),
        "eligible": len(eligible),
        "distributions": distributions,
        "matched_bands": True,
        "score_file_reproduced": True,
        "max_absolute_error": max_error,
        "tolerance": TOLERANCE,
        "eligible_min_time": min(v["measuredTime"] for v in eligible),
        "eligible_max_time": max(v["measuredTime"] for v in eligible),
        "surface_codes": dict(
            sorted(Counter(int(v["value"]) for v in eligible).items())
        ),
        "destination_shares": {
            key: getattr(shares, key)(0).tolist() for key in ("min", "mean", "max")
        },
        "airport_sha256": sha,
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
