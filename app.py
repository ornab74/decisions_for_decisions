"""Road review. Local Llama 2 7B scans on Windows and Linux."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Keep NumPy in the UI lightweight. The separate Llama worker tunes its own threads.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from live_client import DEFAULT_KEY, SOURCES, decode, local_token, new_key
from local_engine import LocalClient
from local_runtime import DEVICES, ROOT

VERSION = "3.0.0"


def command_line(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        action="version",
        version=f"Road review {VERSION} / local Llama 2 7B",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for choice, desc in (
        ("gui", "open the desktop (default)"),
        ("tui", "start the keyboard interface"),
        ("setup", "install the engine and the verified Llama plus decision weights"),
        ("verify", "load and verify the selected local model without downloading"),
        ("self-test", "run all four example scenes through Llama"),
        ("route", "compare three simulated corridors through a shared world"),
        ("destination", "simulate a location with 81 Llama grid cells"),
        ("scene", "review a scene file or JSON lines from stdin"),
        ("serve", "start a signed local Llama scanner on loopback"),
        ("gui-test", "test the desktop with the real model"),
        ("gui-benchmark", "measure a real Linux GUI run"),
    ):
        p = sub.add_parser(choice, help=desc)
        p.add_argument("--models", type=Path, help="directory with llama.bin and h200/")
        p.add_argument(
            "--device",
            choices=DEVICES,
            help="inference processor (default auto or saved choice)",
        )
        if choice == "tui":
            p.add_argument("--plain", action="store_true")
        if choice in ("destination", "gui", "tui"):
            from destination import add_simulation_options

            add_simulation_options(p)
        if choice in ("gui", "tui"):
            p.add_argument(
                "--receipts",
                type=Path,
                help="Opt in to saving destination JSON including the resolved coordinates in this directory",
            )
        if choice == "route":
            from destination import clock_arg

            p.add_argument("place")
            p.add_argument("--origin")
            p.add_argument("--at", type=clock_arg)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument(
                "--legacy", action="store_true", help="Use the original v1 route model"
            )
            p.add_argument("--audit", action="store_true")
            p.add_argument("--json", action="store_true")
        if choice == "destination":
            p.add_argument("place")
            p.add_argument("--json", action="store_true")
            p.add_argument("--source", choices=SOURCES, default="NAZA")
            p.add_argument(
                "--weather",
                choices=("simulation", "cached", "refresh"),
                default="simulation",
            )
            p.add_argument("--snapshot", type=Path)
        if choice == "scene":
            p.add_argument("file", type=Path, nargs="?")
        if choice == "serve":
            p.add_argument("--port", type=int, default=8765)
            p.add_argument("--key-file", type=Path)
            p.add_argument("--destination-mode", choices=("simulation", "cached"))
    init = sub.add_parser(
        "init", help="create a private scanner key outside the program"
    )
    init.add_argument("--key-file", type=Path, default=DEFAULT_KEY)
    sub.add_parser("weights", help="standalone weight downloader, see weights --help")
    sub.add_parser(
        "package-test", help="verify packaged assets before installing Llama"
    )
    return parser.parse_args(argv or ["gui"])


def package_test():
    import motion
    import route_estimator
    import route_lab

    route_lab.weights()
    route_estimator.bundle()
    from local_runtime import FROZEN, WORKER_FILES, lockfile, uv_path
    from weights import BUNDLES, verify_file

    for name in BUNDLES["destination"]:
        verify_file(name, ROOT / name)
    if FROZEN:
        verify_file("spatial/head.npz", ROOT / "engine/spatial/head.npz")
        for name in WORKER_FILES:
            if not (ROOT / "engine" / name).is_file():
                raise ValueError(f"Missing {name}")
        if not all(p.is_file() for p in (uv_path(), lockfile("cpu"), lockfile("cuda"))):
            raise ValueError("Missing installer dependency")
        for excluded in (
            "results/seattle.json",
            "flow/weights.npz",
            "flow/report.json",
            "portable/weights.npz",
            "cpu/model.pt",
        ):
            if (ROOT / excluded).exists():
                raise ValueError(f"Unexpected historical file in runtime: {excluded}")
    values = motion.raster(motion.trajectories()[0][0])
    if len(values) != 2 or not all(0 <= p <= 1 for p in values.values()):
        raise RuntimeError("Vision check failed")
    print("Package verified. Install or load the Llama model separately.")


def self_test(client):
    from smoke_live import cases

    scenes, expected = zip(*cases(), strict=True)
    outputs = client.predict_many(scenes)
    labels = [r["label"] for r in outputs]
    if tuple(labels) != expected or not all(r["review_required"] for r in outputs):
        raise RuntimeError(f"Unexpected scene choices {labels}")
    print(
        json.dumps(
            {
                "release": VERSION,
                "backend": client.status(),
                "inference": outputs[0]["inference"],
                "labels": labels,
            }
        )
    )


def serve(args, client):
    from waitress import serve as listen

    from inference_service import PrivateAPI

    if not 1 <= args.port <= 65535:
        raise ValueError("Invalid port")
    api = PrivateAPI(client, local_token(args.key_file), args.destination_mode)
    print("Verified local Llama 2 on", client.status()["device"], flush=True)
    print("Private scanner on 127.0.0.1 port", args.port, flush=True)
    listen(
        api,
        host="127.0.0.1",
        port=args.port,
        threads=4,
        expose_tracebacks=False,
        max_request_body_size=24576,
        max_request_header_size=8192,
        connection_limit=32,
        channel_timeout=1800,
    )


def scene_cli(client, args):
    def evaluate(stream):
        errors = False
        for line in stream:
            try:
                if len(line) > 65536:
                    raise ValueError("One scene may be at most 64 KiB")
                output = client.predict(decode(line))
            except (
                ValueError,
                TypeError,
                RuntimeError,
                RecursionError,
                OSError,
            ) as error:
                output = {
                    "label": None,
                    "review_required": True,
                    "error": str(error)[:140],
                }
                errors = True
            print(json.dumps(output, allow_nan=False))
        if errors:
            raise SystemExit(1)

    if args.file:
        with args.file.open("rb") as stream:
            evaluate(stream)
    else:
        evaluate(sys.stdin.buffer)


def progress(stage, n, total):
    if total <= 3 or n in (0, total) or (total == 32 and n % 4 == 0):
        print(f"{stage}  {n}/{total}", file=sys.stderr, flush=True)
    elif total > 1024 and n // (128 * 1024**2) != (n - 1024**2) // (128 * 1024**2):
        print(f"{stage}  {n / total:.0%}", file=sys.stderr, flush=True)


def main():
    if os.name == "nt":
        for stream in (sys.stdout, sys.stderr):
            if stream is not None and not stream.isatty():
                stream.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["weights"]:
        import weights

        sys.argv[0] += " weights"
        del sys.argv[1]
        return weights.main()
    args = command_line(sys.argv[1:])
    cmd = args.command
    if cmd == "init":
        new_key(args.key_file)
        print("Created private key file", args.key_file)
        return
    if cmd == "package-test":
        return package_test()
    client = LocalClient(args.models, args.device, progress)
    try:
        if cmd in ("verify", "setup"):
            print(client.describe(), file=sys.stderr)
            print(
                json.dumps(client.setup(check=cmd == "verify", remember=cmd == "setup"))
            )
        elif cmd == "serve":
            serve(args, client)
        elif cmd == "self-test":
            self_test(client)
        elif cmd in ("gui", "gui-test", "gui-benchmark"):
            from live_desktop import open_live

            open_live(
                client,
                ROOT / "h200",
                smoke=cmd == "gui-test",
                benchmark=cmd == "gui-benchmark",
                at=getattr(args, "at", None),
                coupling=getattr(args, "coupling", 0.85),
                receipts=getattr(args, "receipts", None),
            )
        elif cmd == "tui":
            from terminal_ui import Terminal

            Terminal(
                client,
                args.plain,
                at=args.at,
                coupling=args.coupling,
                receipts=args.receipts,
            ).run()
        elif cmd == "route":
            if args.legacy:
                import route_lab
            else:
                import route_v2 as route_lab

            result = route_lab.scan(
                client,
                args.place,
                origin=args.origin,
                at=args.at,
                seed=args.seed,
                audit=args.audit,
            )
            print(
                json.dumps(result, allow_nan=False, indent=2)
                if args.json
                else route_lab.summary(result)
            )
        elif cmd == "destination":
            import destination

            r = destination.via_client(
                client,
                args.place,
                args.source,
                weather=args.weather,
                cache_path=args.snapshot,
                now=args.at,
                coupling=args.coupling,
            )
            print(
                json.dumps(r, indent=2, allow_nan=False)
                if args.json
                else destination.summary(r)
            )
        elif cmd == "scene":
            scene_cli(client, args)
    finally:
        client.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        if not sys.argv[1:] or sys.argv[1] == "gui":
            try:
                from tkinter import messagebox

                messagebox.showerror("Road review", str(exc)[:250])
            except Exception as window_error:  # noqa: BLE001 - Tk can itself fail while reporting startup errors
                print(
                    "Unable to open desktop.", str(window_error)[:140], file=sys.stderr
                )
        sys.exit(str(exc))
