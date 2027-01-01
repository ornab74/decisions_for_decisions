"""Road review desktop and terminal for the Seattle model release."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# The models use short matrix operations. Avoid starting dozens of BLAS
# workers for each simulated lattice, especially on a small laptop.
for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"

from live_client import DEFAULT_KEY, SOURCES, Client, decode, local_token, new_key

ROOT = Path(__file__).resolve().parent
VERSION = "1.0.0"


def command_line(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"Road review {VERSION} / seattle-low-v1"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for choice, desc in (
        ("gui", "open the desktop (default)"),
        ("tui", "start the keyboard interface"),
        ("destination", "simulate one destination"),
        ("scene", "review a scene file or JSON lines from stdin"),
    ):
        p = sub.add_parser(choice, help=desc)
        p.add_argument(
            "--service",
            action="store_true",
            help="Use a separately configured signed service",
        )
        p.add_argument("--url")
        p.add_argument("--key-file", type=Path)
        p.add_argument("--expect", choices=("h200", "llama", "cpu"), default="h200")
        if choice == "tui":
            p.add_argument("--plain", action="store_true")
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
    init = sub.add_parser(
        "init", help="create a private scanner key outside the program"
    )
    init.add_argument("--key-file", type=Path, default=DEFAULT_KEY)
    service = sub.add_parser(
        "serve", help="start the signed offline scanner on loopback"
    )
    service.add_argument("--port", type=int, default=8765)
    service.add_argument("--key-file", type=Path)
    service.add_argument("--destination-mode", choices=("simulation", "cached"))
    sub.add_parser("weights", help="download or verify weights, see weights --help")
    sub.add_parser("self-test", help="verify and run all bundled models offline")
    sub.add_parser(
        "replay", help="repeat the frozen Seattle check, including the original clock"
    )
    sub.add_parser("gui-test", help="test all packaged tabs in a desktop session")
    if sys.platform == "linux":
        sub.add_parser(
            "gui-benchmark", help="measure RAM and scan time in the Linux GUI"
        )
    args = parser.parse_args(argv or ["gui"])
    if (
        args.command in ("gui", "tui", "destination", "scene")
        and not args.service
        and (args.url or args.key_file)
    ):
        parser.error("Add --service for network settings. Offline is the default.")
    return args


def replay(client):
    import destination
    import local_engine

    record = local_engine.data()[2]
    result = destination.via_client(
        client, record["place"], now=datetime.fromisoformat(record["utc"])
    )
    score = result["lattice"]["nonlocal"]
    if score["label"] != record["expected"]["label"] or any(
        abs(value - record["expected"]["scores"][name]) > 2e-6
        for name, value in score["scores"].items()
    ):
        raise RuntimeError("Seattle replay diverged from the released score table.")
    return result


def self_test(client):
    import local_engine
    from smoke_live import cases

    result = replay(client)
    for scene, label in cases():
        for source in SOURCES:
            output = client.predict(scene, source)
            if output["label"] != label or output["review_required"] is not True:
                raise RuntimeError("Scene check failed")
    frame = local_engine.trajectories()[0][0]
    values = local_engine.raster(frame)
    if len(values) != 2 or not all(0 <= p <= 1 for p in values.values()):
        raise RuntimeError("Vision check failed")
    print(
        json.dumps(
            {
                "release": VERSION,
                "verified": True,
                "offline": True,
                "seattle": result["lattice"]["nonlocal"],
                "scenario_count": result["scenario_count"],
                "scanner_checks": 8,
                "raster": values,
                "sha256": client.status()["portable_sha256"],
            }
        )
    )


def serve(args):
    from waitress import serve as listen

    from inference_service import PrivateAPI
    from local_engine import PortableModel

    if not 1 <= args.port <= 65535:
        raise ValueError("Invalid port")
    api = PrivateAPI(PortableModel(), local_token(args.key_file), args.destination_mode)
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


def main():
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
    if cmd == "serve":
        return serve(args)
    if getattr(args, "service", False):
        client = Client(args.url, local_token(args.key_file), args.expect)
        client.spatial_engine = True
    else:
        from local_engine import OfflineClient

        client = OfflineClient()
    if cmd == "self-test":
        self_test(client)
    elif cmd == "replay":
        import destination

        print("Seattle reference replay / fixed query time")
        print(destination.summary(replay(client)))
    elif cmd in ("gui", "gui-test", "gui-benchmark"):
        from live_desktop import open_live

        open_live(
            client,
            ROOT / "h200",
            smoke=cmd == "gui-test",
            benchmark=cmd == "gui-benchmark",
        )
    elif cmd == "tui":
        from terminal_ui import Terminal

        Terminal(client, args.plain).run()
    elif cmd == "destination":
        import destination

        r = destination.via_client(
            client,
            args.place,
            args.source,
            weather=args.weather,
            cache_path=args.snapshot,
        )
        print(
            json.dumps(r, indent=2, allow_nan=False)
            if args.json
            else destination.summary(r)
        )
    elif cmd == "scene":
        scene_cli(client, args)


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
