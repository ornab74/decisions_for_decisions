"""Download and verify release files with Python 3.11+ and its standard library."""

import argparse
import hashlib
import http.client
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REVISION = "5e5aa30871f43d203f2b1adbd544c7b80f565a3d853ef6126f06a1262527dfe1"
RAW = f"https://raw.githubusercontent.com/ornab74/decisions_for_decisions/{REVISION}/"
BASE_URL = "https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML/resolve/main/llama-2-7b-chat.ggmlv3.q8_0.bin"
FILES = {
    "spatial/head.npz": (
        49670,
        "e26d83988c803bbd6ca4f3ae255471693e54b33e8000d786a903d04f6c338038",
    ),
    "spatial/report.json": (
        7528,
        "7325be3a4a89bda9f3385cb365a42e7bc1ee244348b95cb1db59879314802680",
    ),
    "spatial/training.json.gz": (
        152026,
        "7722de8354f3dec686a10b6205f48feee6228b047563ed57cea48c921c5ada2b",
    ),
    "portable/vision.npz": (
        116344,
        "1fa913673268347d9794dff9f6bd2a1951381f0f3ec8f3264f4747c2150c72ab",
    ),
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
    "inference": ("h200/report.json", "h200/model.pt", "llama.bin"),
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
    "spatial": ("spatial/head.npz", "spatial/report.json"),
    "training": ("spatial/training.json.gz",),
    "destination": (
        "spatial/head.npz",
        "spatial/report.json",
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


def _lock(out):
    """Release on close, including an interrupted download."""
    if os.name == "nt":
        import msvcrt

        out.seek(0)
        msvcrt.locking(out.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _transfer(url, name, out, size, progress):
    offset = out.seek(0, os.SEEK_END)
    if offset == size:
        return
    if not 0 <= offset < size:
        raise ValueError(f"Unexpected partial file length for {name}")
    if shutil.disk_usage(Path(out.name).parent).free < size - offset:
        raise ValueError(f"Need {(size - offset) / 1e9:.2f} GB free space for {name}")
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=180
    ) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError("HTTPS is required for downloads")
        if response.status == 206:
            if (
                response.headers.get("Content-Range")
                != f"bytes {offset}-{size - 1}/{size}"
            ):
                raise ValueError("Invalid download range")
        elif response.status == 200:
            out.truncate(0)
            out.seek(0)
        else:
            raise OSError(f"Unexpected response {response.status}")
        while chunk := response.read(1024 * 1024):
            if out.tell() + len(chunk) > size:
                raise ValueError(f"Download for {name} exceeds its expected length")
            out.write(chunk)
            if progress:
                progress(out.tell())
    out.flush()
    os.fsync(out.fileno())
    if out.tell() != size:
        raise OSError(f"Incomplete transfer for {name}")


def fetch(name, path, *, check=False, progress=None):
    if path.is_symlink():
        raise ValueError(f"Refusing a symlink at {path}")
    if check or path.exists():
        verify_file(name, path)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    url = BASE_URL if name == "llama.bin" else RAW + name
    size = FILES[name][0]
    temp = path.with_name(path.name + ".part")
    if temp.is_symlink():
        raise ValueError(f"Refusing a symlink at {temp}")
    if progress is None:
        print(f"Downloading {name} ({size:,} bytes)", flush=True)
    with temp.open("a+b") as out:
        _lock(out)
        if os.fstat(out.fileno()).st_nlink != 1:
            raise ValueError("Refusing a shared partial file")
        for attempt in range(4):
            try:
                _transfer(url, name, out, size, progress)
                break
            except (OSError, http.client.HTTPException) as error:
                if attempt == 3:
                    raise OSError(
                        f"Could not finish {name}. Rerun to resume."
                    ) from error
                time.sleep(2**attempt)
        # Hash on the same descriptor that holds the Windows byte-range lock.
        out.seek(0)
        if hashlib.file_digest(out, "sha256").hexdigest() != FILES[name][1]:
            out.truncate(0)
            raise ValueError(f"SHA-256 mismatch for {name}")
    try:
        if os.name == "nt":
            temp.rename(path)
        else:
            os.link(temp, path)
            temp.unlink()
    except FileExistsError:
        verify_file(name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "bundles",
        choices=BUNDLES,
        nargs="+",
        help="Choose inference for the external CPU or CUDA files. The app bundles the spatial head. Use spatial and training for the research files.",
    )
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
