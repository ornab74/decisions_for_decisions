"""Constrained six-token Llama decoding, run inside the isolated worker."""

import secrets
import time
import warnings

import torch

import llama
from grid_spec import digest

LETTERS = "ABCDEF"


def decoder_rows(base, ids):
    # GGJT stores Q8_0 in 34-byte blocks of 32 weights. Read only allowed rows.
    offset, shape, kind = base.specs["output.weight"]
    if kind != 8 or shape != (32000, 4096):
        raise ValueError("Unexpected Llama vocabulary projection")
    stride = 4096 // 32 * 34
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given buffer is not writable")
        return torch.stack(
            [
                llama.tensor(
                    base.buf,
                    (offset + i * stride, (4096,), 8),
                    base.device,
                    torch.float32,
                )
                for i in ids
            ]
        )


@torch.inference_mode()
def decode(base, prompts, progress):
    if (
        not isinstance(prompts, list)
        or len(prompts) != 4
        or any(
            not isinstance(p, str)
            or len(p) > 1800
            or not p.startswith("[INST]")
            or not p.endswith("[action]")
            for p in prompts
        )
    ):
        raise ValueError("Expected four constrained route queries")
    start = time.monotonic()
    ids = [llama.encode(c, base.vocab) for c in LETTERS]
    if any(len(seq) != 2 for seq in ids):
        raise ValueError("Expected single-token route choices")
    ids = [seq[1] for seq in ids]
    tokens = [llama.encode(p, base.vocab) for p in prompts]
    residual, attention, _, stats = base.scan(tokens, progress)
    hidden = base.readout(residual, attention)
    logits = hidden @ decoder_rows(base, ids).T
    if not torch.isfinite(logits).all():
        raise RuntimeError("Nonfinite route logits")
    raw = logits.cpu().tolist()
    base.check_file()
    stats.update(
        scan_id=secrets.token_hex(12),
        layers=32,
        protocol="route-choices-v1",
        device=base.device,
        choices=LETTERS,
        token_ids=ids,
        prompt_sha256=digest(prompts),
        logits_sha256=digest(raw),
        tokens_sha256=digest(tokens),
        elapsed_ms=round((time.monotonic() - start) * 1000, 2),
    )
    progress("Llama route decoder", 32, 32)
    return {"inference": stats, "logits": raw}
