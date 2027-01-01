"""Run an existing checkpoint, connect a private scanner or open the live desktop."""

import argparse
import json
import sys
from pathlib import Path

from live_client import DEFAULT_KEY, Client, decode, local_token, new_key


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    key = commands.add_parser(
        "init", help="Create a new local secret without printing it"
    )
    key.add_argument("--key-file", type=Path, default=DEFAULT_KEY)
    key.add_argument(
        "--sealed", action="store_true", help="Generate a separate remote transport key"
    )
    for name in ("serve", "bridge", "gui", "check", "predict"):
        p = commands.add_parser(name)
        p.add_argument("--key-file", type=Path)
        p.add_argument(
            "--expect",
            choices=["cpu", "h200", "llama", "any"],
            default="any" if name == "serve" else "h200",
        )
        if name in ("serve", "bridge"):
            p.add_argument("--port", type=int, default=8765)
            p.add_argument(
                "--destination-mode",
                choices=("simulation", "cached"),
                help="Opt in to simulated bands for signed destination-only scanner requests",
            )
            p.add_argument("--sealed-key", type=Path, required=name == "bridge")
        else:
            p.add_argument("--url")
        if name == "serve":
            p.add_argument("folder", type=Path)
            p.add_argument("--base", type=Path)
            p.add_argument(
                "--external", action="store_true", help="Only valid with --sealed-key"
            )
        if name == "bridge":
            p.add_argument("--remote", required=True)
    return parser.parse_args(argv)


def start(args):
    from waitress import serve

    from inference_service import Model, PrivateAPI, Remote, SealedAPI

    host = "127.0.0.1"
    if args.command == "bridge":
        backend = Remote(args.remote, args.sealed_key, args.expect)
        print("Verified remote", json.dumps(backend.status()), flush=True)
        app = PrivateAPI(backend, local_token(args.key_file), args.destination_mode)
    else:
        if args.external and not args.sealed_key:
            raise ValueError(
                "An external listener requires a dedicated sealed transport key"
            )
        if args.sealed_key and (args.key_file or args.destination_mode):
            raise ValueError("Choose either sealed transport or private QRS")
        backend = Model(args.folder, args.base, args.expect)
        if args.sealed_key:
            app = SealedAPI(backend, args.sealed_key)
            if args.external:
                host = "0.0.0.0"
        else:
            app = PrivateAPI(backend, local_token(args.key_file), args.destination_mode)
    print(f"Serving {type(app).__name__} on {host} port {args.port}", flush=True)
    serve(
        app,
        host=host,
        port=args.port,
        threads=4,
        max_request_body_size=24576,
        max_request_header_size=8192,
        channel_timeout=15,
        connection_limit=64,
        cleanup_interval=5,
        expose_tracebacks=False,
        ident="road-review",
    )


def main(argv=None):
    args = arguments(argv)
    if args.command == "init":
        new_key(args.key_file, args.sealed)
        print(f"Created private key file {args.key_file}")
        return
    if args.command in ("serve", "bridge"):
        start(args)
        return
    client = Client(args.url, local_token(args.key_file), args.expect)
    if args.command == "gui":
        from desktop import run

        run(Path(__file__).resolve().parent / "h200", None, client=client)
    elif args.command == "check":
        print(json.dumps(client.status(), indent=2))
    else:
        bad = False
        for raw in sys.stdin.buffer:
            try:
                data = client.predict(decode(raw))
            except (
                OSError,
                ValueError,
                TypeError,
                RuntimeError,
                RecursionError,
            ) as exc:
                data = {"label": None, "review_required": True, "error": str(exc)[:180]}
                bad = True
            print(json.dumps(data, allow_nan=False), flush=True)
        if bad:
            sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
