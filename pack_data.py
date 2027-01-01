"""Publish only the deterministic simulator outputs, never imported observations."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from road import DATA_SHA
from simulate import SPLITS, build


def package():
    folder = Path("results")
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        rows, manifest = build(tmp)
        if manifest["sha256"] != DATA_SHA:
            raise ValueError("Unexpected scenario fingerprint")
        approved = folder / "approved.zip"
        with ZipFile(approved, "w") as z:
            for name in [s + ".jsonl" for s in SPLITS] + ["manifest.json", "votes.md"]:
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o644 << 16
                data = (Path(tmp) / name).read_bytes()
                z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
                if name in ("manifest.json", "votes.md"):
                    (folder / name).write_bytes(data)
        with ZipFile(approved) as z:
            for part in SPLITS:
                exported = [json.loads(s) for s in z.read(part + ".jsonl").splitlines()]
                if [(r["observation"], tuple(r["labels"])) for r in exported] != rows[
                    part
                ]:
                    raise ValueError("Archive mismatch")
        print(hashlib.sha256(approved.read_bytes()).hexdigest(), approved)


if __name__ == "__main__":
    package()
