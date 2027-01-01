"""Build a compact lookup for the exact GeoNames slice. Check every name and record."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import places


def build():
    raw = gzip.decompress(places.checked("places.csv.gz", places.PLACE_SHA))
    rows = []
    source = io.BytesIO(raw)
    while line := source.readline():
        _, city, _, _, _, _, _, _ = next(csv.reader([line.decode("utf-8")]))
        name = places.norm(city).encode("utf-8")
        rows.append((zlib.crc32(name), source.tell() - len(line)))
    if len(rows) != 161662:
        raise ValueError("Unexpected record count")
    return np.asarray(sorted(rows), dtype="<u4").T.copy().tobytes()


def check():
    expected = {}
    raw = places.checked("places.csv.gz", places.PLACE_SHA)
    with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8") as stream:
        for identity, city, country, region, lat, lon, people, tz in csv.reader(stream):
            expected.setdefault(places.norm(city), []).append(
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
    db = places.index()[0]
    for name, rows in expected.items():
        if db.get(name) != rows:
            raise ValueError(f"Changed match for {name}")
    print(
        "Exact order and values confirmed for",
        len(expected),
        "normalized names and",
        sum(map(len, expected.values())),
        "rows",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--write", action="store_true", help="generate a new places.idx file"
    )
    opts = p.parse_args()
    path = places.ASSETS / "places.idx"
    if opts.write:
        with path.open("xb") as out:
            out.write(build())
    else:
        if build() != path.read_bytes():
            raise ValueError("Lookup differs from pinned data")
        check()
