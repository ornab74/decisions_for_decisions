"""Inspect local destination operators and intervene on one input at a time.

All outputs are freshly computed. This audit reads no previous scores, GUI
receipts or training features. Results describe a numerical simulation.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import city_grid
import grid_spec as spec
import places
import road
from local_runtime import settings
from weights import BUNDLES, FILES, verify_file

SHAPES = {
    (4096, 4096): "square",
    (11008, 4096): "expand",
    (4096, 11008): "reduce",
    (3, 4096): "readout",
}
BLOCK = ["square"] * 3 + ["attention"] * 2 + ["square", "expand", "expand", "reduce"]
KEY = "base.blocks.31.w.attention_wo"
TARGETS = {
    "London": "London, UK",
    "Sydney": "Sydney, AU",
    "Seattle": "Seattle, WA",
    "Tokyo": "Tokyo, JP",
}
WHEN = datetime(2027, 1, 1, 6, 30, tzinfo=UTC)


def digest(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


class Trace(TorchFunctionMode):
    """Pass through every operation and inspect the actual tensors in each call."""

    def __init__(self):
        super().__init__()
        self.events = []
        self.devices = set()
        self.queries = set()
        self.final = self.head = self.bias = self.hidden = self.logits = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func is F.linear:
            x, w = args[:2]
            event = SHAPES.get(tuple(w.shape))
            if event:
                self.events.append(event)
                self.devices.add(x.device.type)
                if event == "square" and tuple(x.shape) == (1, 2 * spec.SITES, 4096):
                    if self.final is not None:
                        raise RuntimeError("More than one final projection")
                    self.final = w.detach().cpu()
                if event == "readout":
                    self.head, self.bias = w.detach().cpu(), args[2].detach().cpu()
                    self.hidden = x.detach().cpu()
                    self.logits = out.detach().cpu()
        elif func is F.scaled_dot_product_attention:
            q = args[0]
            self.queries.add(tuple(q.shape))
            self.events.append("attention")
            self.devices.add(q.device.type)
        return out

    def verify(self, model, projection, weight, bias, result):
        info = result["inference"]
        if (
            self.events != BLOCK * 32 + ["readout"]
            or self.devices != {model.device}
            or self.queries != {(2, 16, info["text_tokens"] + spec.SITES, 128)}
        ):
            raise RuntimeError(
                f"Unexpected operators {Counter(self.events)}, {self.queries}, {self.devices}"
            )
        for w, target in (
            (self.final, projection),
            (self.head, weight),
            (self.bias, bias),
        ):
            if w is None or w.dtype != torch.float32 or not torch.equal(w, target):
                raise RuntimeError(
                    "Observed projection differed from the verified file"
                )
        if (
            tuple(self.hidden.shape) != (2, spec.SITES, 4096)
            or digest(self.hidden[0, spec.CENTER]) != info["center_hidden_sha256"]
            or digest(self.hidden[1, spec.CENTER]) != info["control_hidden_sha256"]
        ):
            raise RuntimeError("Readout input differed from the hidden-state receipt")
        for i, key in enumerate(("nonlocal", "local")):
            if self.logits[i].tolist() != result["logits"][key]:
                raise RuntimeError(
                    "Reported scores differ from raw linear layer outputs"
                )
        return dict(Counter(self.events))


def audit(folder, device, *, matched_clock=True):
    for key in BUNDLES["decision"]:
        verify_file(key, folder / key)
    verify_file("spatial/head.npz", ROOT / "spatial/head.npz")
    model = road.load(folder / "h200", folder / "llama.bin", device=device)
    projection = torch.load(
        folder / "h200/model.pt", map_location="cpu", weights_only=True
    )[KEY]
    with np.load(ROOT / "spatial/head.npz", allow_pickle=False) as f:
        w = torch.from_numpy(f["weight"])
        b = torch.from_numpy(f["bias"])

    grids = {
        k: city_grid.prepare(places.resolve(query), WHEN, [])[0]
        for k, query in TARGETS.items()
    }
    original = grids["London"]
    other = grids["Sydney"]
    cases = dict(grids)
    cases["London repeat"] = original
    cases["London without long links"] = dict(original, coupling=0.0)
    # Synthetic interventions. Keep even the literal London clock and offset
    # unchanged so there is no temporal cue to the change of city identity.
    cases["Identity only"] = dict(
        original, **{k: other[k] for k in ("name", "lat", "lon")}
    )
    cases["Field only"] = dict(original, cells=other["cells"])
    cells = np.array(original["cells"])
    cells[spec.DIST[spec.CENTER] >= 3, :2] = 1.0
    cases["Distant queues only"] = dict(original, cells=cells.tolist())
    if matched_clock:
        for name, query in TARGETS.items():
            if name == "London":
                continue
            p = places.resolve(query)
            clock = WHEN.replace(tzinfo=ZoneInfo(p.timezone)).astimezone(UTC)
            cases[name + " at 06:30 local"] = city_grid.prepare(p, clock, [])[0]

    report = {
        "task": "Simulated six-minute queue bands. No observations of road conditions.",
        "device": model.device,
        "torch": str(torch.__version__),
        "at_utc": WHEN.isoformat(),
        "weather": "off",
        "order": list(spec.LABELS),
        "verified_inputs": {
            key: FILES[key][1] for key in (*BUNDLES["inference"], "spatial/head.npz")
        },
        "projection": KEY,
        "projection_tensor_sha256": digest(projection),
        "head_tensor_sha256": digest(w),
        "scans": {},
    }
    outputs = report["scans"]
    ref = None
    for name, grid in cases.items():
        print(f"Running {name}", file=sys.stderr, flush=True)
        with Trace() as trace:
            result = model.grid(grid)
        spec.require_result(result, grid)
        calls = trace.verify(model, projection, w, b, result)
        info = result["inference"]
        scores = result["logits"]
        view = spec.interpret(scores)
        h = trace.hidden[0, spec.CENTER]
        if ref is None:
            ref = h.clone()
        outputs[name] = {
            "identity": {k: grid[k] for k in ("name", "lat", "lon", "at", "coupling")},
            "field_sha256": spec.digest(grid["cells"]),
            "operators": calls,
            "tensor_checks": "passed",
            "hidden_l2_from_london": torch.linalg.vector_norm(h - ref).item(),
            "inference": info,
            "nonlocal_logits_sha256": spec.digest(scores["nonlocal"]),
            "nonlocal_logits": scores["nonlocal"][spec.CENTER],
            "local_logits": scores["local"][spec.CENTER],
            "prediction": view["nonlocal"],
            "nearby_only": view["local"],
            "max_probability_shift": view["center_delta"],
        }
        print(
            f"{name}  {view['nonlocal']['label']}  {outputs[name]['nonlocal_logits']}  {info['elapsed_ms'] / 1000:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        if name == "London without long links":
            report["zero_coupling_exact_all_sites"] = (
                scores["nonlocal"] == scores["local"]
            )
            report["zero_coupling_exact_state"] = (
                info["center_hidden_sha256"] == info["control_hidden_sha256"]
            )
        del trace

    first = outputs["London"]
    repeat = outputs["London repeat"]
    zero = outputs["London without long links"]
    if len({item["inference"]["scan_id"] for item in outputs.values()}) != len(cases):
        raise RuntimeError("Repeated execution identity")
    for key in ("token_ids_sha256", "center_hidden_sha256"):
        if len({outputs[name]["inference"][key] for name in TARGETS}) != len(TARGETS):
            raise RuntimeError("City token sequences or centre states coincide")
    if len({outputs[name]["nonlocal_logits_sha256"] for name in TARGETS}) != len(
        TARGETS
    ):
        raise RuntimeError("City logits coincide")
    for name in ("Identity only", "Field only", "Distant queues only"):
        row = outputs[name]
        if (
            row["hidden_l2_from_london"] == 0
            or row["nonlocal_logits"] == first["nonlocal_logits"]
            or (
                row["inference"]["token_ids_sha256"]
                == first["inference"]["token_ids_sha256"]
            )
            != (name != "Identity only")
            or (row["field_sha256"] == first["field_sha256"])
            != (name == "Identity only")
        ):
            raise RuntimeError(f"Failed location or field intervention {name}")
    np.testing.assert_allclose(
        first["nonlocal_logits"], repeat["nonlocal_logits"], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        first["local_logits"], zero["nonlocal_logits"], rtol=1e-5, atol=1e-5
    )
    report["repeat_exact_all_sites"] = (
        first["nonlocal_logits_sha256"] == repeat["nonlocal_logits_sha256"]
    )
    report["verified_ordered_blocks_per_scan"] = 32
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--skip-matched-clock", action="store_true")
    args = parser.parse_args()
    report = audit(
        *settings(args.models, args.device), matched_clock=not args.skip_matched_clock
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out is None:
        print(text)
    else:
        args.out.write_text(text + "\n", encoding="utf-8")
