"""Exercise two pinned upstream clients without booting the Roadscanner web application."""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx

from live_client import FIELDS, LABELS, Client
from qrs_internal_auth import sign_request, verify_response
from smoke_live import cases

HOME = Path(__file__).resolve().parent
NAZA_PATCHED = "e7e106500f9f6b4eb7127f8a42e6c0014f00c63c55f993cd6df5d2ef5fddc3d6"
NAZA_LOCAL = "6d8b22d93787a2d10d86f2da4db1842362517de3997924a7edbb58f224314780"
NAZA_GRID = "50948078e82bbcb2a4e2c0f1b6d1e6c642e549a595b009a5b69c34156f6f8882"
SCANNER_LOCAL = "d7bd0b57feaab37801b48699cf69ca0873f8653ba45e2fa85aa556af3be5d307"
SCANNER = "415a797a446f6ebf627d9c44f9ec3f90c5cc65b7d910767fcda96206169c28ec"
AUTH = "f405f6e0b1e6bee1f4093bda1a317f920c44bfa1830f09072cee7fc6f48d4ef0"


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() not in {
        SCANNER: (SCANNER, SCANNER_LOCAL),
        NAZA_PATCHED: (NAZA_PATCHED, NAZA_LOCAL, NAZA_GRID),
    }.get(digest, (digest,)):
        raise ValueError(
            f"Unsupported file {path}. Use the documented revisions and NAZA patch."
        )
    return data


def scanner_api(path):
    # Only the final service client definitions. Importing all of main.py
    # would also boot databases, admin accounts, geocoding and key storage.
    checked(path / "qrs_internal_auth.py", AUTH)
    checked(HOME / "qrs_internal_auth.py", AUTH)
    body = ast.parse(checked(path / "main.py", SCANNER)).body
    names = (
        "_llama_service_config",
        "llama_service_status",
        "llama_local_ready",
        "llama_local_predict_risk",
    )
    selected = {
        node.name: node
        for node in body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in names
    }
    module = ast.Module(body=[selected[name] for name in names], type_ignores=[])
    scope = {
        "os": os,
        "httpx": httpx,
        "json": json,
        "urlsplit": urlsplit,
        "sign_request": sign_request,
        "verify_response": verify_response,
        "logger": logging.getLogger("roadscanner-check"),
    }
    exec(compile(module, str(path / "main.py"), "exec"), scope)  # noqa: S102 - pinned digest, selected client definitions only
    return scope


def naza_scan(path, scene, env):
    checked(path / "main.py", NAZA_PATCHED)
    with tempfile.TemporaryDirectory() as folder:
        proc = subprocess.run(
            [sys.executable, str(path / "main.py"), "--road-review-fields"],
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            input="".join(scene[k] + "\n" for k in FIELDS),
            timeout=1800,
            check=True,
        )
    if "Manual review required." in proc.stdout:
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("Risk band "):
            return line.split()[-1]
    raise RuntimeError("NAZA did not produce a valid review")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--naza", type=Path, default=HOME.parent / "NAZA")
    parser.add_argument("--roadscanner", type=Path, default=HOME.parent / "roadscanner")
    parser.add_argument("--expect", default="llama", choices=["h200", "llama"])
    parser.add_argument(
        "--destination",
        action="store_true",
        help="Test the destination-only mode of a simulation-enabled private server",
    )
    args = parser.parse_args()
    client = Client(expected=args.expect)
    backend = client.status()
    scanner = scanner_api(args.roadscanner.resolve())
    env = {
        "QRS_LLAMA_API_URL": client.url,
        "QRS_LLAMA_API_TOKEN": client.token.decode(),
        "NO_PROXY": "127.0.0.1,localhost,::1",
        "no_proxy": "127.0.0.1,localhost,::1",
        "PYTHONPATH": str(HOME),
        "ROAD_EXPECT": args.expect,
    }
    print(backend["device"], backend["sha256"])
    with patch.dict(os.environ, env):
        if not scanner["llama_local_ready"]():
            sys.exit("Roadscanner cannot reach the signed API")
        for scene, target in cases():
            naza = naza_scan(args.naza.resolve(), scene, env)
            scanner_payload = dict(
                scene,
                location="unused",
                vehicle_type="car",
                destination="unused",
                quantum_results="unused",
            )
            qrs = asyncio.run(scanner["llama_local_predict_risk"](scanner_payload))
            # Confirm abstention came from the model, not a network error.
            raw = client.predict(scene, "Roadscanner")
            if not (
                naza == qrs == raw["label"] == target
                and raw["backend"]["instance"] == backend["instance"]
                and (target is not None or "unverified sensor notes" in raw["flags"])
            ):
                sys.exit(f"Integration mismatch on {target} case")
            print("PASS", target or "review", "through both upstream clients")
        if args.destination:
            place = "Seattle, WA"
            start_minute = int(time.time()) // 60
            with tempfile.TemporaryDirectory() as tmp:
                cli = subprocess.run(
                    [
                        sys.executable,
                        str(args.naza.resolve() / "main.py"),
                        "--road-review",
                    ],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    text=True,
                    input=place + "\n",
                    timeout=1800,
                    check=True,
                )
            band = next(
                (
                    line.split()[-1]
                    for line in cli.stdout.splitlines()
                    if line.startswith("SIMULATED band")
                ),
                None,
            )
            blank = dict.fromkeys(FIELDS, "unknown")
            blank.update(destination=place, location="unused", vehicle_type="car")
            qrs = asyncio.run(scanner["llama_local_predict_risk"](blank))
            if (
                band not in LABELS
                or qrs not in LABELS
                or "81 cells" not in cli.stdout
                or "32 layers" not in cli.stdout
                or not re.search(r"Raw logits SHA-256\s+[a-f0-9]{64}", cli.stdout)
                or (start_minute == int(time.time()) // 60 and band != qrs)
                or client.status()["instance"] != backend["instance"]
            ):
                sys.exit(
                    "Destination-only check failed. Start with --destination-mode simulation"
                )
            print(
                "PASS fresh destination grids, NAZA",
                band,
                "Roadscanner",
                qrs,
                "(separate simulation clocks)",
            )


if __name__ == "__main__":
    main()
