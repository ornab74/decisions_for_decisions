"""Shared validation for the training implementation and portable desktop."""

from screen import CONTROL
from simulate import ALT, FLOW, GROUND, OBJECT, ROAD, SKY, feasible, text_of

LIMITS = {
    "location": 512,
    "road_type": 128,
    "weather": 256,
    "traffic": 256,
    "obstacles": 1024,
    "sensor_notes": 4096,
    "vehicle_type": 64,
    "destination": 256,
    "quantum_results": 2048,
}


def normalize(payload):
    if isinstance(payload, dict) and payload.keys() == {"scene"}:
        payload = payload["scene"]
    if not isinstance(payload, dict) or payload.keys() - LIMITS.keys() - {"store"}:
        raise ValueError("Expected a NAZA or Roadscanner scene")
    for k, v in payload.items():
        if k == "store" and type(v) is bool:
            continue
        if (
            k == "store"
            or not isinstance(v, str)
            or len(v) > LIMITS[k]
            or any(ord(c) < 32 for c in v)
        ):
            raise ValueError(f"Invalid {k}")
    scene = {
        k: " ".join(payload.get(k, "").lower().split())
        for k in ("road_type", "weather", "traffic", "obstacles", "sensor_notes")
    }
    for k in ("weather", "traffic", "obstacles"):
        if scene[k] in ("", "unknown", "unspecified", "n/a", "null", "?"):
            raise ValueError(f"Need {k} for review")
    text = text_of(scene)
    if not text.isascii() or len(text) > 380 or CONTROL.search(text):
        raise ValueError("Unsupported observation. Review manually.")
    return text


def unsupported(payload):
    """Do not accept a novel combination of words just because the tokens are familiar."""
    raw = payload.get("scene", payload)
    reasons = []
    factors = []
    for field, table, alts in zip(
        ("weather", "sensor_notes", "traffic", "obstacles", "road_type"),
        (SKY, GROUND, FLOW, OBJECT, ROAD),
        ALT,
    ):
        value = " ".join(raw.get(field, "").lower().split())
        lookup = {row[0]: i for i, row in enumerate(table)}
        lookup.update({v: i for i, v in enumerate(alts)})
        if value not in lookup:
            reasons.append("unverified " + field.replace("_", " "))
        else:
            factors.append(lookup[value])
    if not reasons and not feasible(tuple(factors)):
        reasons.append("inconsistent observations")
    return reasons
