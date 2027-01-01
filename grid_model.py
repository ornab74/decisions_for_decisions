"""Run the destination projection on complete layer-32 site states."""

import secrets
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import grid_llama
import grid_spec as spec
from weights import FILES, verify_file

HEAD = "spatial/head.npz"


def parameters(device):
    path = Path(__file__).resolve().parent / HEAD
    verify_file(HEAD, path)
    with np.load(path, allow_pickle=False) as blob:
        if set(blob.files) != {"weight", "bias"}:
            raise ValueError("Unexpected spatial readout")
        arrays = [blob[k] for k in ("weight", "bias")]
    for value, shape in zip(arrays, ((3, 4096), (3,)), strict=True):
        if (
            value.shape != shape
            or value.dtype != np.float32
            or not np.isfinite(value).all()
        ):
            raise ValueError("Invalid spatial readout parameters")
    return tuple(torch.as_tensor(a, device=device) for a in arrays)


@torch.inference_mode()
def scan(base, grid, progress=None):
    """Class scores use only Llama states. No mixing with the grid after inference."""
    started = time.perf_counter()
    spec.validate(grid)
    weight, bias = parameters(base.device)
    hidden, batch = grid_llama.features(base, [grid], progress=progress)
    logits = F.linear(hidden[0], weight, bias)
    if not torch.isfinite(logits).all():
        raise RuntimeError("Invalid spatial logits")
    raw = dict(zip(("nonlocal", "local"), logits.cpu().tolist(), strict=True))
    token_count = len(batch.ids[0])
    center = hidden[0, :, spec.CENTER]
    stats = {
        "protocol": spec.OUTPUT,
        "scan_id": secrets.token_hex(12),
        "layers": 32,
        "device": base.device,
        "dtype": str(base.dtype).split(".")[-1],
        "storage": "resident" if base.resident else "streamed",
        "prompts": 1,
        "branches": 2,
        "sites": spec.SITES,
        "input_tokens": token_count + 2 * spec.SITES,
        "text_tokens": token_count,
        "prefix_sha256": spec.digest(batch.prompts[0]),
        "token_ids_sha256": spec.digest(batch.ids[0]),
        "input_sha256": spec.digest(grid),
        "spatial_head_sha256": FILES[HEAD][1],
        "center_hidden_sha256": grid_llama.token_signature(center[0]),
        "control_hidden_sha256": grid_llama.token_signature(center[1]),
        "center_hidden_l2_delta": (center[0] - center[1]).norm().item(),
        "last_layer_far_attention": batch.far[0][0],
        "center_attention": batch.centre_attention[0][0],
        "control_far_attention": batch.far[1][0],
        "logits_sha256": spec.digest(raw),
        "elapsed_ms": round(1000 * (time.perf_counter() - started), 2),
    }
    if progress:
        progress("Llama 2 7B spatial readout", 32, 32)
    return {"inference": stats, "logits": raw}
