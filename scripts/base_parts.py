"""Package and reassemble the pinned third-party base for the backup release."""

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weights import FILES, verify_file  # noqa: E402

SIZE = FILES["llama.bin"][0]
CHUNK = 896 * 1024 * 1024
COUNT = (SIZE + CHUNK - 1) // CHUNK


def filename(i):
    if not 1 <= i <= COUNT:
        raise ValueError("Unexpected part")
    return f"llama-2-7b-q8-{i:02d}-of-{COUNT:02d}.zip"


def write_part(base, folder, i):
    path = folder / filename(i)
    length = min(CHUNK, SIZE - (i - 1) * CHUNK)
    if base.stat().st_size != SIZE:
        raise ValueError("Base length mismatch")
    with (
        base.open("rb") as src,
        zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as z,
    ):
        src.seek((i - 1) * CHUNK)
        with z.open("payload", "w") as dest:
            while length:
                chunk = src.read(min(length, 4 * 1024 * 1024))
                if not chunk:
                    raise ValueError("Unexpected EOF")
                dest.write(chunk)
                length -= len(chunk)
        for name in ("LICENSE", "Notice", "USE_POLICY.md"):
            z.write(ROOT / "h200" / name, name)
        z.write(ROOT / "SHA256SUMS.base", "SHA256SUMS.base")
        z.writestr(
            "README.txt",
            f"Part {i} of {COUNT} from TheBloke/Llama-2-7B-Chat-GGML. Review the enclosed license and use policy. Reassemble with python scripts/base_parts.py join DIRECTORY from the Road review repository.\n",
        )
    with path.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), path.name, sep="  ")


def join(folder, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as dest:
        tmp = Path(dest.name)
    try:
        with tmp.open("wb") as dest:
            for i in range(1, COUNT + 1):
                with zipfile.ZipFile(folder / filename(i)) as z:
                    if z.getinfo("payload").file_size != min(
                        CHUNK, SIZE - (i - 1) * CHUNK
                    ):
                        raise ValueError("Unexpected part length")
                    with z.open("payload") as f:
                        shutil.copyfileobj(f, dest, 4 * 1024 * 1024)
        verify_file("llama.bin", tmp)
        os.link(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    print("Verified base", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["pack", "join", "count"])
    p.add_argument("folder", nargs="?", type=Path, default=Path("."))
    p.add_argument("--base", type=Path, default=Path("llama.bin"))
    p.add_argument("--index", type=int, choices=range(1, COUNT + 1))
    args = p.parse_args()
    if args.mode == "pack":
        if args.index is None:
            p.error("Specify --index to write one part")
        write_part(args.base, args.folder, args.index)
    elif args.mode == "count":
        print(COUNT)
    else:
        join(args.folder, args.base)
