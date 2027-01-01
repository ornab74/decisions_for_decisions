# City index

[GeoNames](https://www.geonames.org/) geographic data is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This is a modified extract of the cities1000, country and US state files distributed with [geonamescache 3.0.1](https://pypi.org/project/geonamescache/3.0.1/). The code license does not replace the data license.

The compressed CSV keeps the GeoNames ID, name, country, administrative code, latitude, longitude, population and time zone. The companion JSON keeps country and US state names. Rebuild with Python 3.12, `python -m pip install geonamescache==3.0.1` and `python scripts/build_places.py`. The script checks the input city table. Compression versions can change the output bytes. Verify the bundled files from the repository root with `sha256sum -c assets/SHA256SUMS`.

Names resolve locally to city centres. The index omits many small settlements, addresses, roads and alternate spellings. A matched city does not identify an exact street or the location of any person.

The desktop uses `places.idx` to find a small range of candidate rows without keeping 161,662 Python objects in memory. The first half of the index contains sorted 32-bit CRC values for normalized UTF-8 city names. The second half contains byte offsets into the decompressed CSV in corresponding order. Both arrays are little-endian. Candidate names are always compared in full. A CRC collision cannot select another name. SHA-256 authenticates the bytes against the pinned digest in the source.

Run `python scripts/index_places.py` to regenerate the index in memory and check every candidate against the original CSV lookup. The test compares every field and preserves order for ambiguous names. To create a missing index from the original CSV, run `python scripts/index_places.py --write`. Neither command downloads any data.
