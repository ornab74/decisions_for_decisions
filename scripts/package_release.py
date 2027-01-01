"""Collect native installers, licenses, model files and SHA-256 manifests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dist/RoadReview"
OUT = ROOT / "release"
WINDOWS = os.name == "nt"
ARCH = {"x86_64": "x64", "amd64": "x64", "arm64": "arm64", "aarch64": "arm64"}[
    platform.machine().lower()
]
NAME = f"RoadReview-3.0.0-{'Windows' if WINDOWS else 'Linux'}-{ARCH}"


def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def licenses():
    folder = APP / "licenses"
    folder.mkdir(exist_ok=True)
    for src in (
        "LICENSE",
        "h200/Notice",
        "h200/LICENSE",
        "h200/USE_POLICY.md",
        "assets/README.md",
    ):
        d = folder / src
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / src, d)
    names = [
        "customtkinter",
        "darkdetect",
        "numpy",
        "tzdata",
        "waitress",
        "pillow",
        "uv",
        "packaging",
    ]
    for name in names:
        package = importlib.metadata.distribution(name)
        for entry in package.files or []:
            if not any(
                v in entry.name.lower()
                for v in ["license", "licence", "copying", "notice"]
            ):
                continue
            if entry.suffix.lower() not in ("", ".txt", ".rst", ".md"):
                continue
            dst = folder / name / entry.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(package.locate_file(entry), dst)
    for src in (
        Path(sys.base_prefix) / "LICENSE.txt",
        Path(sys.base_prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "LICENSE.txt",
    ):
        if src.is_file():
            shutil.copyfile(src, folder / "Python.txt")
            break


def bundle():
    OUT.mkdir(exist_ok=True)
    exe = APP / ("RoadReview.exe" if WINDOWS else "RoadReview")
    if not exe.is_file():
        raise ValueError("Build the native executable first")
    licenses()
    for src, dst in [
        ("docs/road-review.png", "road-review.png"),
        ("docs/START-HERE.txt", "START-HERE.txt"),
        ("docs/SPATIAL.md", "SPATIAL.md"),
        ("REQUIREMENTS.md", "REQUIREMENTS.md"),
        ("LOCAL_SETUP.md", "LOCAL_SETUP.md"),
        ("SHA256SUMS", "WEIGHTS.sha256"),
        ("SHA256SUMS.base", "BASE.sha256"),
    ]:
        shutil.copyfile(ROOT / src, APP / dst)
    if WINDOWS:
        (APP / "Terminal.cmd").write_text(
            '@echo off\n"%~dp0RoadReview.exe" tui\n', encoding="ascii"
        )
    else:
        shutil.copyfile(ROOT / "scripts/install-linux.sh", APP / "install.sh")
        (APP / "install.sh").chmod(0o755)
    manifest = APP / "MANIFEST.sha256"
    manifest.write_bytes(
        "".join(
            f"{digest(p)}  {p.relative_to(APP).as_posix()}\n"
            for p in sorted(APP.rglob("*"))
            if p.is_file() and p != manifest
        ).encode()
    )
    if WINDOWS:
        shutil.make_archive(
            str(OUT / (NAME + "-portable")), "zip", APP.parent, APP.name
        )
    else:
        with tarfile.open(OUT / (NAME + ".tar.gz"), "w:gz", compresslevel=6) as out:
            out.add(APP, arcname="RoadReview")
    print("Packaged", NAME)


def checksums():
    paths = sorted(
        [
            p
            for p in OUT.glob("RoadReview-*")
            if p.is_file() and p.suffix in (".zip", ".exe", ".gz", ".json")
        ]
    )
    if not paths:
        raise ValueError("No native packages")
    output = "".join(f"{digest(p)}  {p.name}\n" for p in paths)
    print(output)
    (OUT / "SHA256SUMS.txt").write_bytes(output.encode())


if __name__ == "__main__":
    if sys.argv[1:] == ["--checksums"]:
        checksums()
    else:
        bundle()
