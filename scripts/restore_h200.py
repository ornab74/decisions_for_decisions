"""Verify and restore all 30 project files inventoried on the original H200."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import weights  # noqa: E402

ARCHIVE = ROOT / "backup/h200-run.tar.gz"
INVENTORY = ROOT / "backup/h200-inventory.json"
ARCHIVE_SHA = "ef779ca081d1f9150ff808b974d1c8a1fb07b886ac5355be91baaf81111d6e41"
INVENTORY_SHA = "1c34a0e296d3ea18a54b56d55d8aceb509ffad1a2500265fb150fa6e7cd1ed26"


def verify(path, sha, size=None):
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        raise ValueError(f"Missing or incomplete file {path}")
    with path.open("rb") as src:
        actual = hashlib.file_digest(src, "sha256").hexdigest()
    if actual != sha:
        raise ValueError(f"SHA-256 failed for {path}")


def restore(target, base, check=False):
    verify(ARCHIVE, ARCHIVE_SHA)
    verify(INVENTORY, INVENTORY_SHA)
    records = json.loads(INVENTORY.read_bytes())
    folder = target / "decision"
    folder.mkdir()
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        for item in archive:
            key = PurePosixPath(item.name)
            if (
                not item.isfile()
                or item.size > 1_000_000
                or key.is_absolute()
                or ".." in key.parts
                or "\\" in item.name
                or ":" in item.name
            ):
                raise ValueError("Unrecognized archive member")
            out = target.joinpath(*key.parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as stream:
                stream.write(archive.extractfile(item).read())
    if (target / "manifest.json").read_bytes() != INVENTORY.read_bytes():
        raise ValueError("Inventory mismatch")
    for name, meta in records.items():
        dest = folder / name
        if name == "llama.bin":
            source = base
        elif name == "run/model.pt":
            source = ROOT / "h200/model.pt"
        else:
            source = dest
        if source != dest and not check:
            shutil.copyfile(source, dest)
            source = dest
        verify(source, meta["sha256"], meta["size"])
        if name.startswith("run/"):
            verify(ROOT / "h200" / Path(name).name, meta["sha256"], meta["size"])
    for f in ("LICENSE", "Notice", "USE_POLICY.md"):
        shutil.copyfile(ROOT / "h200" / f, target / f)
    shutil.copyfile(ROOT / "backup/replay.sh", target / "replay.sh")
    print(
        f"Verified {len(records)} of {len(records)} project files, {sum(m['size'] for m in records.values()):,} bytes."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--out", type=Path, help="New directory, requires about 7.3 GB free"
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify every file without making another base copy",
    )
    parser.add_argument("--base", type=Path, default=ROOT / "llama.bin")
    parser.add_argument(
        "--download-base", action="store_true", help="Fetch the pinned base if missing"
    )
    args = parser.parse_args()
    if args.download_base:
        weights.fetch("llama.bin", args.base)
    out = args.out
    if out:
        if out.exists() or out.is_symlink():
            parser.error("Choose an unused destination")
        out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent if out else None) as tmp:
        work = Path(tmp) / "restore"
        work.mkdir(mode=0o700)
        restore(work, args.base, check=args.check)
        if out:
            if out.exists() or out.is_symlink():
                raise FileExistsError(out)
            os.rename(work, out)
            print("Restored project into", out)


if __name__ == "__main__":
    main()
