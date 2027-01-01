"""Observe real PyTorch operations on the destination batch, without reading any reference scores."""

import argparse
import hashlib
import json
import mmap
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lattice
import llama
import road
from local_runtime import settings
from weights import BUNDLES, FILES, verify_file

SHAPES = {(4096, 4096): "square", (11008, 4096): "expand", (4096, 11008): "reduce"}
BLOCK = ["square"] * 3 + ["attention", "square", "expand", "expand", "reduce"]
KEY = "base.blocks.31.w.attention_wo"


def tensor_sha(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


class ForwardTrace(TorchFunctionMode):
    """Observe the inputs to real operations. Always return their original results."""

    def __init__(self):
        super().__init__()
        self.events = []
        self.final = None
        self.devices = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func is F.linear:
            x, w = args[:2]
            event = SHAPES.get(tuple(w.shape))
            if event:
                self.events.append(event)
                self.devices.add(x.device.type)
                if event == "square" and tuple(x.shape) == (28, 4096):
                    if self.final is not None:
                        raise RuntimeError("More than one final projection")
                    self.final = w.detach().cpu()
        elif func is F.scaled_dot_product_attention:
            q = args[0]
            if q.ndim == 4 and q.shape[1] == 32 and q.shape[-1] == 128:
                self.events.append("attention")
                self.devices.add(q.device.type)
        return out

    def check(self, checkpoint, device):
        if self.events != BLOCK * 32 or self.devices != {device}:
            raise RuntimeError(
                f"Unexpected operator trace {Counter(self.events)} on {self.devices}"
            )
        if (
            self.final is None
            or self.final.dtype != torch.float32
            or not torch.equal(self.final, checkpoint)
        ):
            raise RuntimeError(
                "The executed projection did not match the trained checkpoint"
            )


def audit(folder, device):
    for name in BUNDLES["decision"]:
        verify_file(name, folder / name)
    base = folder / "llama.bin"
    predict = road.load(folder / "h200", base, device=device)
    with ForwardTrace() as trace:
        rows = predict.many(lattice.scenarios())
    checkpoint = torch.load(
        folder / "h200/model.pt", map_location="cpu", weights_only=True
    )
    trace.check(checkpoint[KEY], predict.device)
    with base.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as buf:
        _, specs = llama.index(buf)
        initial = llama.tensor(
            buf, specs["layers.31.attention.wo.weight"], "cpu", torch.bfloat16
        ).float()
    changed = int(torch.count_nonzero(initial != trace.final))
    if not changed:
        raise RuntimeError(
            "Expected the trained matrix to differ from the original base"
        )
    counts = Counter(trace.events)
    return {
        "purpose": "Forward-pass audit on 28 simulated scenarios. No historical score file is read.",
        "device": predict.device,
        "torch": str(torch.__version__),
        "input_sha256": {name: FILES[name][1] for name in BUNDLES["inference"]},
        "measured_calls": {
            "attention": counts["attention"],
            "linear_4096x4096": counts["square"],
            "linear_11008x4096": counts["expand"],
            "linear_4096x11008": counts["reduce"],
        },
        "ordered_block_sequence_verified": True,
        "projection": {
            "name": KEY,
            "values": trace.final.numel(),
            "different_from_bf16_base": changed,
            "raw_float32_sha256": tensor_sha(trace.final),
            "checkpoint_tensor_equal": True,
        },
        "mean_risk_selector_weight": {
            key: sum(row["answers"]["risk"]["weights"][key] for row in rows) / len(rows)
            for key in road.EXPERTS
        },
        "inference": rows[0]["inference"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = p.parse_args()
    print(
        json.dumps(
            audit(*settings(args.models, args.device)), indent=2, allow_nan=False
        )
    )
