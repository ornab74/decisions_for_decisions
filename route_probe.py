"""Two isolated soft-token queries per path through the pinned 32-layer model."""

from __future__ import annotations

import numpy as np

from route_features import wave

ANCHORS = ("queue", "braking", "merging", "slippery", "fog", "crossing")
PROMPTS = (
    "[INST] Choose the dominant sustained load along one simulated road. A queue B braking C merge D grip E visibility F crossing. [/INST] [action]",
    "[INST] Challenge the prior choice with co-occurring pressure in consecutive sections. A queue B braking C merge D grip E visibility F crossing. [/INST] [action]",
)
KEYS = ("events", "windows", "base", "links", "vis", "prob")


def prompt_vector(row, prior=None):
    """Integrate receiver evidence over 30 overlapping three-section windows."""
    b, l, v, p = (row[k] for k in ("base", "links", "vis", "prob"))
    events = row["events"]
    focus = None if prior is None else np.pi * events[:, prior]
    energy = wave(b, l, v, p, focus)[:, 0]
    pressure = row["windows"][:, 0]
    joint = events if prior is None else np.minimum(events, events[:, prior, None])

    def span(z):
        return (z[:-2] + z[1:-1] + z[2:]) / 3

    weight = span(energy) * np.exp(12 * (pressure - pressure.max()))
    vector = np.average(span(joint), axis=0, weights=weight)
    vector = 0.55 * vector + 0.45 * span(joint).max(0)
    if prior is not None:
        vector[prior] = 0
    return vector


def probe(base, rows, progress):
    import secrets
    import time

    import torch
    from torch.nn import functional as F

    import llama
    from route_llama import decoder_rows
    from scan_llama import PrefixBatch

    if not 1 <= len(rows) <= 768:
        raise ValueError("Invalid probe count")
    for row in rows:
        for name, shape in zip(
            KEYS, [(32, 6), (30, 4), (32, 8), (32, 32), (32,), (32,)], strict=True
        ):
            x = np.asarray(row[name])
            if (
                x.shape != shape
                or not np.isfinite(x).all()
                or x.min() < 0
                or x.max() > 1.00001
            ):
                raise ValueError("Invalid route signal")
            row[name] = x.astype(np.float64)

    def run():
        start = time.monotonic()
        tokens = [llama.encode(c, base.vocab) for c in "ABCDEF"]
        if not all(len(ids) == 2 for ids in tokens):
            raise ValueError("Invalid output alphabet")
        ids = [x[1] for x in tokens]
        vocab = decoder_rows(base, ids)

        def word(w):
            return base.embedding[llama.encode(w, base.vocab)[1:]].float().mean(0)

        anchors = torch.stack(
            [word(k) + word(c) for k, c in zip(ANCHORS, "ABCDEF", strict=True)]
        )
        scale = word("road").norm()
        prior = [None] * len(rows)
        passes = []
        for turn, prompt in enumerate(PROMPTS):
            base.check_file()
            features = np.stack(
                [prompt_vector(row, j) for row, j in zip(rows, prior, strict=True)]
            )
            coeff = torch.as_tensor(features, dtype=torch.float32, device=base.device)
            # One continuous terminal per path. Equal positions, separate causal paths.
            terminal = (coeff.square() @ anchors) + 0.25 * word("road")
            terminal = F.normalize(terminal, dim=1) * scale
            prefix = llama.encode(prompt, base.vocab)
            # Virtual suffix IDs are positions only, never passed to the vocabulary.
            tree = PrefixBatch(
                [prefix + [32000 + i] for i in range(len(rows))], base.device
            )
            x = torch.cat([base.embedding[prefix], terminal.to(base.dtype)])
            if len(x) != len(tree.ids):
                raise RuntimeError("Shared path layout mismatch")
            for layer in range(32):
                block = (
                    base.blocks[str(layer)]
                    if base.resident or layer == 31
                    else base.block(layer)
                )
                if layer == 31:
                    x = x.float()
                attention = tree.attend(block, x)
                if layer == 31:
                    hidden = base.readout(x[tree.last], attention[tree.last])
                else:
                    x = block.finish(x, attention)
                del block, attention
                if not base.resident:
                    base.release_pages()
                if progress:
                    progress(
                        "Llama 2 route " + ("nomination" if turn == 0 else "challenge"),
                        layer + 1,
                        32,
                    )
            raw = (hidden @ vocab.T).cpu().numpy()
            if not np.isfinite(raw).all():
                raise RuntimeError("Nonfinite routing vector")
            prior = [
                int(
                    np.argmax(
                        [value if k != j else -np.inf for k, value in enumerate(logits)]
                    )
                )
                for j, logits in zip(prior, raw, strict=True)
            ]
            passes.append(
                {
                    "prompt": prompt,
                    "inputs": features.tolist(),
                    "logits": raw.tolist(),
                    "chosen": prior,
                    "layers": 32,
                    "tokens": len(x),
                    "scan_id": secrets.token_hex(12),
                }
            )
        base.check_file()
        return {
            "protocol": "route-probe-v2",
            "device": base.device,
            "dtype": str(base.dtype),
            "letters": ids,
            "passes": passes,
            "elapsed_ms": round(1000 * (time.monotonic() - start), 2),
        }

    with torch.inference_mode():
        return run()


def check_probe(data, rows, device):
    if (
        data["protocol"] != "route-probe-v2"
        or data["device"] != device
        or len(data["passes"]) != 2
    ):
        raise RuntimeError("Incorrect probe protocol")
    prior = [None] * len(rows)
    scans = set()
    for prompt, item in zip(PROMPTS, data["passes"], strict=True):
        scans.add(item["scan_id"])
        raw = np.array(item["logits"])
        expected = np.stack(
            [
                prompt_vector({k: np.asarray(row[k], dtype=float) for k in KEYS}, j)
                for row, j in zip(rows, prior, strict=True)
            ]
        )
        if (
            item["layers"] != 32
            or item["prompt"] != prompt
            or raw.shape != (len(rows), 6)
            or not np.isfinite(raw).all()
            or not np.allclose(expected, item["inputs"], rtol=1e-6, atol=1e-7)
        ):
            raise RuntimeError("Incorrect probe path")
        prior = [
            int(np.argmax([x if i != j else -np.inf for i, x in enumerate(r)]))
            for j, r in zip(prior, raw, strict=True)
        ]
        if prior != item["chosen"]:
            raise RuntimeError("Incorrect probe choice")
    if len(scans) != 2:
        raise RuntimeError("Repeated scan ID")
