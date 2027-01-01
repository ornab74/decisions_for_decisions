"""Bounded tensor inputs shared by the GUI, signed service and Llama worker.

The prompt is constructed here, never accepted as user-supplied instructions.
Rows run north to south. A cell step is one simulated kilometre.
"""

import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime

import numpy as np

SCHEMA = "city-grid-v1"
OUTPUT = "llama-grid-v1"
CHANNELS = ("queue", "inflow", "grip_loss", "sight_loss")
LABELS = ("Low", "Medium", "High")
SIDE = 9
SITES = SIDE * SIDE
CENTER = SITES // 2
XY = np.array([(x, y) for y in range(4, -5, -1) for x in range(-4, 5)], dtype=float)
DIST = np.linalg.norm(XY[:, None] - XY[None, :], axis=-1)
NEAR = (DIST == 1).astype(float)
FAR = np.where(DIST >= 3, np.exp(-DIST / 2.5), 0.0)
FAR /= FAR.sum(1, keepdims=True)
DEFAULT_COUPLING = 0.85


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def clean_name(value):
    return "".join(
        c if c in " .,'’()-" or unicodedata.category(c)[0] in "LMN" else " "
        for c in value
    ).strip()[:96]


def number(x, lo, hi):
    return type(x) in (float, int) and lo <= x <= hi and math.isfinite(x)


def validate(data):
    if not isinstance(data, dict) or set(data) != {
        "schema",
        "name",
        "lat",
        "lon",
        "at",
        "cells",
        "coupling",
    }:
        raise ValueError("Expected a city grid")
    name = data["name"]
    at = data["at"]
    if (
        data["schema"] != SCHEMA
        or not isinstance(name, str)
        or not name
        or name != clean_name(name)
        or not number(data["lat"], -90, 90)
        or not number(data["lon"], -180, 180)
        or not number(data["coupling"], 0, 2)
        or not isinstance(at, str)
        or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d[+-]\d\d:\d\d", at)
        or datetime.fromisoformat(at).isoformat(timespec="minutes") != at
    ):
        raise ValueError("Invalid city grid context")
    cells = data["cells"]
    if (
        not isinstance(cells, list)
        or len(cells) != SITES
        or any(
            not isinstance(row, list)
            or len(row) != len(CHANNELS)
            or any(not number(v, 0, 1) for v in row)
            for row in cells
        )
    ):
        raise ValueError("Expected 81 bounded site vectors")
    return data


def prefix(data):
    validate(data)
    return (
        f"[INST] Simulate road queues around {data['name']} "
        f"({data['lat']:.5f}, {data['lon']:.5f}) at {data['at']}. "
        "Six minutes. [/INST] [action]road_review[/action]"
    )


def links(coupling):
    """Unnormalized attention prior. Only the far term differs between arms."""
    if not number(coupling, 0, 2):
        raise ValueError("Invalid spatial coupling")
    # Give distant edges together the indicated fraction of the adjacent mass.
    return np.eye(SITES) + NEAR + coupling * NEAR.sum(1, keepdims=True) * FAR


def strongest_far(stats):
    """Highest mean final-layer centre attention among permitted far cells."""
    a = stats["center_attention"]
    distant = [i for i, value in enumerate(a) if DIST[CENTER, i] >= 3 and value > 0]
    return sorted(distant, key=lambda i: -a[i])[:4]


def require_result(record, grid):
    """Bind scan metadata and finite output to the exact shared grid input."""
    from weights import FILES

    try:
        stats = record["inference"]
        raw = record["logits"]
        expected = {
            "protocol": OUTPUT,
            "layers": 32,
            "sites": SITES,
            "branches": 2,
            "prompts": 1,
            "prefix_sha256": digest(prefix(grid)),
            "input_sha256": digest(grid),
            "spatial_head_sha256": FILES["spatial/head.npz"][1],
            "logits_sha256": digest(raw),
            "control_far_attention": 0,
        }
        if not isinstance(stats, dict) or any(
            stats.get(k) != v for k, v in expected.items()
        ):
            raise ValueError()
        if (
            not re.fullmatch("[a-f0-9]{24}", stats["scan_id"])
            or any(
                not re.fullmatch("[a-f0-9]{64}", stats[k])
                for k in (
                    "token_ids_sha256",
                    "center_hidden_sha256",
                    "control_hidden_sha256",
                )
            )
            or stats["device"] not in ("cpu", "cuda")
            or type(stats["text_tokens"]) is not int
            or not 1 <= stats["text_tokens"] <= 512 - 2 * SITES
            or stats["input_tokens"] != stats["text_tokens"] + 2 * SITES
            or not number(stats["elapsed_ms"], 0, 1e10)
            or not number(stats["center_hidden_l2_delta"], 0, 2.00001)
            or not number(stats["last_layer_far_attention"], 0, 1.00001)
            or (grid["coupling"] == 0 and stats["last_layer_far_attention"] != 0)
        ):
            raise ValueError()
        attn = stats["center_attention"]
        if (
            not isinstance(attn, list)
            or len(attn) != SITES
            or not all(number(x, 0, 1) for x in attn)
            or abs(sum(attn) - 1) > 1e-5
            or np.any(np.asarray(attn)[links(grid["coupling"])[CENTER] == 0] != 0)
            or abs(
                np.asarray(attn)[DIST[CENTER] >= 3].sum()
                - stats["last_layer_far_attention"]
            )
            > 1e-5
        ):
            raise ValueError()
        if not isinstance(raw, dict) or set(raw) != {"local", "nonlocal"}:
            raise ValueError()
        for rows in raw.values():
            if (
                not isinstance(rows, list)
                or len(rows) != SITES
                or any(
                    not isinstance(row, list)
                    or len(row) != 3
                    or any(not number(n, -1e5, 1e5) for n in row)
                    for row in rows
                )
            ):
                raise ValueError()
        if grid["coupling"] == 0 and not np.allclose(
            raw["nonlocal"], raw["local"], rtol=1e-5, atol=1e-5
        ):
            raise ValueError()
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise RuntimeError("Incomplete or inconsistent Llama grid result") from exc
    return record


def interpret(raw):
    """The destination is site 40, with no downstream geographic weighting."""
    output = {}
    for key in ("local", "nonlocal"):
        z = np.asarray(raw[key], dtype=np.float64)
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        output[key] = {
            "label": LABELS[int(p[CENTER].argmax())],
            "scores": dict(zip(LABELS, p[CENTER].tolist(), strict=True)),
        }
    output["risk_entropy_bits"] = float(
        -(p[CENTER] * np.log2(p[CENTER].clip(1e-15))).sum()
    )
    output["cell_score"] = (p @ np.array([0.0, 0.5, 1.0])).tolist()
    output["cell_bands"] = [LABELS[int(i)] for i in p.argmax(1)]
    output["center_delta"] = max(
        abs(output["local"]["scores"][s] - output["nonlocal"]["scores"][s])
        for s in LABELS
    )
    return output
