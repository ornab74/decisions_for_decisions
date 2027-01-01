"""Rebuild the offline city-centre index from geonamescache 3.0.1 (GeoNames CC BY 4.0)."""

import csv
import gzip
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path

import geonamescache


def main():
    if version("geonamescache") != "3.0.1":
        raise ValueError("Use geonamescache==3.0.1")
    source = Path(geonamescache.__file__).parent / "data/cities1000.json"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "f1937b273666ba745ca01835668389d2443a1e472f4f06b13f1b7b9f465f92a3"
    ):
        raise ValueError("Unexpected city data version")
    cache = geonamescache.GeonamesCache(min_city_population=1000)
    out = Path(__file__).resolve().parents[1] / "assets"
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    for i, city in sorted(cache.get_cities().items()):
        writer.writerow(
            [
                i,
                city["name"],
                city["countrycode"],
                city["admin1code"],
                city["latitude"],
                city["longitude"],
                city["population"],
                city["timezone"],
            ]
        )
    (out / "places.csv.gz").write_bytes(
        gzip.compress(table.getvalue().encode("utf-8"), compresslevel=6, mtime=0)
    )
    lookup = {
        "countries": {k: v["name"] for k, v in cache.get_countries().items()},
        "states": {k: v["name"] for k, v in cache.get_us_states().items()},
    }
    (out / "regions.json").write_text(
        json.dumps(lookup, indent=2, sort_keys=True) + "\n"
    )
    print("Indexed", len(cache.get_cities()), "GeoNames places")


if __name__ == "__main__":
    main()
