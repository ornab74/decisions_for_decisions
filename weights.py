"""Download and verify release files with Python 3.11+ and its standard library."""

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

REVISION = "8cde207e556dcfb29b62884a8e8f6c6f4d544f5a851e5b619206f1f172ff616b"
RAW = f"https://raw.githubusercontent.com/ornab74/decisions_for_decisions/{REVISION}/"
BASE_URL = "https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML/resolve/main/llama-2-7b-chat.ggmlv3.q8_0.bin"
FILES = {
    "portable/weights.npz": (
        1770960,
        "f4ed0f9b67851d2e74403512bc38c81c67efe0eb397b54638d13ad37aecd8b98",
    ),
    "results/seattle.json": (
        6838,
        "174b32db28ee7e4a7ba21f765a75c29d15a471892099953ba48b97e1954b8523",
    ),
    "flow/weights.npz": (
        42402,
        "72c80cb9522ed82ed1a7e973640ae8ee9eefdac1d17af2807db18d616fcc444d",
    ),
    "flow/report.json": (
        4115,
        "9c3edbf81e38f387b390aacadf6b4d420d0b17b72041c5a59f8feae57f6d01db",
    ),
    "assets/places.csv.gz": (
        3501404,
        "97ce9a411a02a293ba5e0fd8ce7dc5d0677e47f0d3f6d5e0fdf16e10c7d31420",
    ),
    "assets/places.idx": (
        1293296,
        "65fffc7e19ad537f049af77b2c0d0a18f98f49f82734c803f856af7a440f34aa",
    ),
    "assets/regions.json": (
        7235,
        "fa9daa2ed91f81a322ad05a951eccf927677e94bfabd8a8370778967fdd91dc5",
    ),
    "cpu/model.pt": (
        1655116,
        "35004743025c7505b7b437969c71c41c65f7438baae5b139b3f74c6380b22ccc",
    ),
    "cpu/report.json": (
        16424,
        "7f55b4c58a376b96a9bcbedda301a78bba5cee82d6881251b9ed8f66275ba87c",
    ),
    "h200/model.pt": (
        75367623,
        "814bcef3e5cd26a6b3ced7c123f53dec4255ef120fd3c6d262eaefb423b7ced7",
    ),
    "h200/report.json": (
        29403,
        "63c7f9ce1135e6ccc52d900d5c4cd9db187f0534fbb7e9856eb9545c1da9bef5",
    ),
    "h200/vision.pt": (
        115077,
        "d478b69e24deb1bd074711c0baa8c7e9649359ef35e43b3e96a0691a2304be7c",
    ),
    "h200/vision.json": (
        1960,
        "fe6ab908c24cdba8df960de61db232091a5dc1feeee32f50f0ded75ef9ca3767",
    ),
    "results/approved.zip": (
        164165,
        "d8335eb5cead4c6fcafb70a5ca2fd61b70fc02d4ecabaec81e48d0d746e0c0a7",
    ),
    "llama.bin": (
        7160799872,
        "3bfdde943555c78294626a6ccd40184162d066d39774bd2c98dae24943d32cc3",
    ),
}
BUNDLES = {
    "portable": (
        "portable/weights.npz",
        "results/seattle.json",
        "cpu/report.json",
        "flow/weights.npz",
        "flow/report.json",
        "assets/places.csv.gz",
        "assets/places.idx",
        "assets/regions.json",
    ),
    "destination": (
        "flow/weights.npz",
        "flow/report.json",
        "assets/places.csv.gz",
        "assets/places.idx",
        "assets/regions.json",
    ),
    "cpu": ("cpu/model.pt", "cpu/report.json"),
    "vision": ("h200/vision.pt", "h200/vision.json"),
    "decision": ("h200/model.pt", "h200/report.json"),
    "data": ("results/approved.zip",),
    "base": ("llama.bin",),
    "release": tuple(k for k in FILES if k != "llama.bin"),
    "all": tuple(FILES),
}


def verify_file(name, path):
    size, expected = FILES[name]
    if path.stat().st_size != size:
        raise ValueError(f"{path} has the wrong length, expected {size:,} bytes")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(name, path, *, check=False, progress=None):
    if path.is_symlink():
        raise ValueError(f"Refusing a symlink at {path}")
    if check or path.exists():
        verify_file(name, path)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    url = BASE_URL if name == "llama.bin" else RAW + name
    size = FILES[name][0]
    print(f"Downloading {name} ({size:,} bytes)", flush=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".part", delete=False
    ) as out:
        temp = Path(out.name)
    try:
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            temp.open("wb") as dest,
        ):
            if not response.geturl().startswith("https://"):
                raise ValueError("HTTPS is required for downloads")
            while chunk := response.read(1024 * 1024):
                if dest.tell() + len(chunk) > size:
                    raise ValueError(f"Download for {name} exceeds its expected length")
                dest.write(chunk)
                if progress:
                    progress(dest.tell())
            dest.flush()
            os.fsync(dest.fileno())
        verify_file(name, temp)
        # Publish atomically. Another download may have won the race.
        try:
            os.link(temp, path)
        except FileExistsError:
            verify_file(name, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", choices=BUNDLES, nargs="+")
    parser.add_argument("--dest", default=Path("."), type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Verify locally without a network request"
    )
    args = parser.parse_args()
    for name in dict.fromkeys(n for bundle in args.bundles for n in BUNDLES[bundle]):
        path = args.dest / name
        try:
            fetch(name, path, check=args.check)
        except (OSError, ValueError, urllib.error.URLError) as err:
            sys.exit(f"Could not verify {name}. {err}. Existing files are preserved.")
        print(f"OK  {FILES[name][1]}  {path}", flush=True)


if __name__ == "__main__":
    main()
