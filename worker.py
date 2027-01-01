"""Isolated, offline PyTorch inference worker. Only stdin and stdout carry requests."""

import json
import os
import secrets
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def send(**payload):
    print(json.dumps(payload, allow_nan=False, separators=(",", ":")), flush=True)


def progress(message, done, total):
    send(progress=[message, done, total])


def run(models, device):
    import grid_model
    import grid_spec
    import road
    from scan_llama import ScanBackbone, select_device
    from weights import BUNDLES, FILES, verify_file

    device = select_device(device)
    if device == "cpu":
        cores = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
        threads = int(os.getenv("ROAD_THREADS", str(min(8, cores))))
        if not 1 <= threads <= 256:
            raise ValueError("Set ROAD_THREADS to a number from 1 to 256")
        road.torch.set_num_threads(threads)

    def signatures():
        return [
            ScanBackbone.signature((models / p).stat()) for p in BUNDLES["inference"]
        ]

    initial = signatures()
    for name in BUNDLES["decision"]:
        verify_file(name, models / name)
    # The loader checks the base on the very same descriptor it memory-maps.
    predict = road.load(
        models / "h200", models / "llama.bin", device=device, progress=progress
    )
    if signatures() != initial:
        raise RuntimeError("Model files changed while loading")
    grid_model.parameters(device)
    info = {
        "ready": True,
        "kind": "llama",
        "device": road.torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "engine": device,
        "torch": str(road.torch.__version__),
        "threads": road.torch.get_num_threads(),
        "sha256": FILES["h200/model.pt"][1],
        "base_sha256": FILES["llama.bin"][1],
        "training": "SIMULATED",
        "grid_protocol": grid_spec.OUTPUT,
        "spatial_head_sha256": FILES[grid_model.HEAD][1],
        "instance": secrets.token_hex(6),
    }
    send(backend=info)
    for line in sys.stdin.buffer:
        if signatures() != initial:
            raise RuntimeError("A verified weight file changed. Reload the model.")
        request = json.loads(line)
        try:
            if set(request) == {"grid", "request_id"}:
                reply = predict.grid(request["grid"], progress)
            elif set(request) == {"probe", "request_id"}:
                reply = {"probe": predict.route_probe(request["probe"], progress)}
            elif set(request) == {"route_prompts", "request_id"}:
                reply = predict.route_choices(request["route_prompts"], progress)
            elif set(request) == {"scenes", "request_id"}:
                reply = {"results": predict.many(request["scenes"], progress)}
            else:
                raise ValueError("Unknown local inference request")
        except ValueError as exc:
            send(invalid=str(exc))
            continue
        if signatures() != initial:
            raise RuntimeError("Weights changed during inference")
        send(**reply, request_id=request["request_id"])


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]), sys.argv[2])
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        MemoryError,
    ) as err:
        send(error=f"{type(err).__name__} {str(err)[:450]}")
        sys.exit(1)
