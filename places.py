"""Private local destination matching. Coordinates refer to destinations, never devices."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import re
import unicodedata
import zlib
from dataclasses import dataclass
from datetime import timedelta, timezone
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
PLACE_SHA = "97ce9a411a02a293ba5e0fd8ce7dc5d0677e47f0d3f6d5e0fdf16e10c7d31420"
REGION_SHA = "fa9daa2ed91f81a322ad05a951eccf927677e94bfabd8a8370778967fdd91dc5"
INDEX_SHA = "65fffc7e19ad537f049af77b2c0d0a18f98f49f82734c803f856af7a440f34aa"
ALIASES = {
    "nyc": "new york city",
    "la": "los angeles",
    "new york": "new york city",
    "washington dc": "washington",
    "sf": "san francisco",
    "sao paulo city": "sao paulo",
    "munich": "munchen",
    "mumbai city": "mumbai",
    "beijing city": "beijing",
    "tokyo city": "tokyo",
}
CANADA = {
    "AB": "01",
    "BC": "02",
    "MB": "03",
    "NB": "04",
    "NL": "05",
    "NS": "07",
    "ON": "08",
    "PE": "09",
    "QC": "10",
    "SK": "11",
    "YT": "12",
    "NT": "13",
    "NU": "14",
}
AUSTRALIA = {
    "ACT": "01",
    "NSW": "02",
    "NT": "03",
    "QLD": "04",
    "SA": "05",
    "TAS": "06",
    "VIC": "07",
    "WA": "08",
}
COORD = re.compile(r"([+-]?\d{1,3}(?:\.\d+)?)\s*,\s*([+-]?\d{1,3}(?:\.\d+)?)")
STREET = re.compile(
    r"^\d+[a-z]?\s+|\b(st|street|way|rd|road|ave|avenue|lane|ln|drive|dr|blvd|boulevard)$"
)


def norm(text):
    return " ".join(
        "".join(
            ch if ch.isalnum() else " "
            for ch in unicodedata.normalize("NFKD", text.casefold())
            if not unicodedata.combining(ch)
        ).split()
    )


@dataclass(frozen=True, slots=True)
class Place:
    name: str
    lat: float
    lon: float
    people: int | None
    timezone: str | None
    geo_id: str | None
    resolution: str

    def clock(self, utc):
        if self.timezone:
            try:
                return utc.astimezone(ZoneInfo(self.timezone)), "civil"
            except ZoneInfoNotFoundError:
                pass
        return utc.astimezone(
            timezone(timedelta(hours=round(self.lon / 15)))
        ), "approximate solar"


def checked(name, pin):
    data = (ASSETS / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("GeoNames index checksum mismatch")
    return data


class CityRows:
    """Read only matching records. A CRC narrows the range, never identifies a city."""

    def __init__(self):
        index_data = checked("places.idx", INDEX_SHA)
        self.keys, self.offsets = np.frombuffer(index_data, dtype="<u4").reshape(2, -1)
        raw = io.BytesIO()
        with gzip.GzipFile(
            fileobj=io.BytesIO(checked("places.csv.gz", PLACE_SHA))
        ) as stream:
            while block := stream.read(256 * 1024):
                raw.write(block)
        self.lines = raw.getvalue()

    def get(self, name):
        key = np.uint32(zlib.crc32(name.encode("utf-8")))
        start = self.keys.searchsorted(key, side="left")
        stop = self.keys.searchsorted(key, side="right")
        rows = []
        for position in self.offsets[start:stop]:
            i = int(position)
            j = self.lines.index(b"\n", i)
            row = self.lines[i:j].decode("utf-8")
            identity, city, country, region, lat, lon, people, tz = next(
                csv.reader([row])
            )
            if norm(city) == name:
                rows.append(
                    (
                        city,
                        country,
                        region,
                        float(lat),
                        float(lon),
                        int(people),
                        tz,
                        identity,
                    )
                )
        return rows or None

    def __contains__(self, name):
        return bool(self.get(name))


@cache
def index():
    regions = json.loads(checked("regions.json", REGION_SHA))
    countries = {norm(name): code for code, name in regions["countries"].items()}
    countries.update(
        {
            "usa": "US",
            "united states of america": "US",
            "uk": "GB",
            "england": "GB",
            "scotland": "GB",
            "wales": "GB",
        }
    )
    states = {norm(name): code for code, name in regions["states"].items()}
    return CityRows(), countries, states


def distances(lat, lon, coordinates):
    """Great-circle distance in km. Longitude wraps at the antimeridian."""
    a, b = np.radians(np.asarray(coordinates, dtype=float)).T
    y, x = math.radians(lat), math.radians(lon)
    h = np.sin((a - y) / 2) ** 2 + math.cos(y) * np.cos(a) * np.sin((b - x) / 2) ** 2
    return 12742.0 * np.arcsin(np.sqrt(h.clip(0, 1)))


def describe(r):
    city, cc, reg = r[:3]
    region = ""
    if cc == "US":
        region = reg
    elif cc in ("CA", "AU"):
        region = next(
            (k for k, v in (CANADA if cc == "CA" else AUSTRALIA).items() if v == reg),
            "",
        )
    return ", ".join(filter(None, [city, region, cc]))


def resolve(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 256
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError("Enter one town, city or coordinate pair.")
    text = value.strip()
    pair = COORD.fullmatch(text)
    if pair:
        lat, lon = map(float, pair.groups())
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Latitude or longitude out of range.")
        return Place(
            "Destination coordinates", lat, lon, None, None, None, "coordinates"
        )
    db, countries, states = index()
    parts = [norm(p) for p in text.split(",")]
    if not all(parts) or len(parts) > 5:
        raise ValueError("Try city, state, country or decimal latitude, longitude.")
    if len(parts) == 1:
        key = parts[0]
        if key not in db and key not in ALIASES and " " in key:
            stem, suffix = key.rsplit(" ", 1)
            if (stem in db or stem in ALIASES) and 2 <= len(suffix) <= 3:
                parts = [stem, suffix]
    # Never reinterpret a rejected city as a different city named by its
    # state or country. Only discard a recognizable street prefix.
    if len(parts) >= 2 and STREET.search(parts[0]) and parts[0] not in db:
        parts = parts[1:]
    token = parts[0]
    key = ALIASES.get(token, token)
    rows = list(db.get(key) or db.get(token) or ())
    for suffix in parts[1:]:
        s = re.sub(r" \d{5}(?: \d{4})?$", "", suffix)
        region = states.get(s, s.upper())
        cc = countries.get(s, s.upper())
        rows = [
            r
            for r in rows
            if (
                r[1] == cc
                and (
                    s not in {"england", "scotland", "wales"}
                    or r[2] == {"england": "ENG", "scotland": "SCT", "wales": "WLS"}[s]
                )
            )
            or (r[1] == "US" and r[2] == region)
            or (r[1] == "CA" and r[2] == CANADA.get(s.upper()))
            or (r[1] == "AU" and r[2] == AUSTRALIA.get(s.upper()))
            or (r[1] == "GB" and r[2] == s.upper())
        ]
    if not rows:
        raise ValueError(
            "No local match. Try a city and region, or decimal latitude, longitude."
        )
    rows.sort(key=lambda r: -r[5])
    if len(rows) > 1 and rows[0][5] < 5 * max(1, rows[1][5]):
        choices = " or ".join(dict.fromkeys(describe(r) for r in rows[:3]))
        raise ValueError(
            "Several matches. Specify a region, for example " + choices + "."
        )
    city = rows[0]
    return Place(
        describe(city), city[3], city[4], city[5], city[6], city[7], "city centre"
    )
