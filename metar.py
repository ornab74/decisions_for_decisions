"""Optional global aviation weather import. No destination is sent to the weather provider."""

import csv
import gzip
import hashlib
import io
import math
import os
import re
import tempfile
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from places import distances

URL = "https://aviationweather.gov/data/cache/metars.cache.csv.gz"
CACHE = Path(
    os.getenv(
        "ROAD_WEATHER_FILE", Path.home() / ".cache" / "road-review" / "metars.csv.gz"
    )
)
MAX_BYTES = 4 * 1024 * 1024
MAX_INFLATED = 16 * 1024 * 1024
RADIUS_KM = 45
MAX_AGE_MIN = 90


@dataclass(frozen=True, slots=True)
class Station:
    code: str
    at: datetime
    lat: float
    lon: float
    temp: float | None
    visibility_mi: float | None
    wx: str


def parse(blob):
    if len(blob) > MAX_BYTES:
        raise ValueError("Weather snapshot is too large")
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as gz:
        raw = gz.read(MAX_INFLATED + 1)
    if len(raw) > MAX_INFLATED:
        raise ValueError("Expanded snapshot is too large")
    stream = io.StringIO(raw.decode("utf-8-sig"))
    reader = csv.DictReader(stream)
    required = {
        "station_id",
        "observation_time",
        "latitude",
        "longitude",
        "temp_c",
        "visibility_statute_mi",
        "wx_string",
    }
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("Unsupported METAR snapshot")
    for row in reader:
        if any(
            row.get(k) == "TRUE"
            for k in (
                "no_signal",
                "maintenance_indicator_on",
                "present_weather_sensor_off",
            )
        ):
            continue
        try:
            code = row["station_id"]
            stamp = datetime.fromisoformat(row["observation_time"])
            lat, lon = float(row["latitude"]), float(row["longitude"])
            temp = float(row["temp_c"]) if row["temp_c"] else None
            vis = (
                float(row["visibility_statute_mi"].rstrip("+"))
                if row["visibility_statute_mi"]
                else None
            )
            wx = (row["wx_string"] or "").strip()
            if (
                not re.fullmatch(r"[A-Z0-9]{3,5}", code)
                or not stamp.tzinfo
                or not (-90 <= lat <= 90 and -180 <= lon <= 180)
                or (temp is not None and not -100 <= temp <= 60)
                or (vis is not None and not 0 <= vis <= 150)
                or not re.fullmatch("[ +A-Z-]{0,48}", wx)
                or (vis is None and not wx)
            ):
                continue
            yield Station(code, stamp, lat, lon, temp, vis, wx)
        except (AttributeError, ValueError, TypeError):
            continue


def refresh(path=CACHE):
    path = Path(path)
    with urllib.request.urlopen(URL, timeout=18) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError("Weather download requires HTTPS")
        data = response.read(MAX_BYTES + 1)
    rows = list(parse(data))
    now = datetime.now(UTC)
    if len(rows) < 100 or not any(
        0 <= (now - row.at).total_seconds() <= MAX_AGE_MIN * 60 for row in rows
    ):
        raise ValueError("No fresh global snapshot. Existing cache was preserved.")
    path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return len(rows)


def load_cache(path=CACHE):
    with Path(path).open("rb") as stream:
        blob = stream.read(MAX_BYTES + 1)
    return list(parse(blob)), hashlib.sha256(blob).hexdigest()


def nearby(rows, place, now):
    current = {}
    for row in rows:
        age = (now - row.at).total_seconds() / 60
        if not 0 <= age <= MAX_AGE_MIN:
            continue
        if row.code not in current or current[row.code].at < row.at:
            current[row.code] = row
    if not current:
        return []
    candidates = list(current.values())
    d = distances(place.lat, place.lon, [(r.lat, r.lon) for r in candidates])
    result = []
    for ix in d.argsort()[:4]:
        km = float(d[ix])
        if km > RADIUS_KM:
            break
        r = candidates[ix]
        age = (now - r.at).total_seconds() / 60
        east = (
            111.195
            * ((r.lon - place.lon + 180) % 360 - 180)
            * math.cos(math.radians((r.lat + place.lat) / 2))
        )
        north = 111.195 * (r.lat - place.lat)
        result.append(
            {
                "station": r.code,
                "east_km": round(east, 3),
                "north_km": round(north, 3),
                "km": round(km, 2),
                "age_min": round(age, 2),
                "time": r.at.isoformat(),
                "temp_c": r.temp,
                "visibility_mi": r.visibility_mi,
                "weather_code": r.wx,
                "weight": math.exp(-km / 25 - age / 80),
                "provenance": "IMPORTED",
            }
        )
    return result


if __name__ == "__main__":
    print("Cached", refresh(), "station records from NOAA Aviation Weather Center")
