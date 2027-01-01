"""Finite, nonlocal destination experiment. No inference of a device or hidden road state."""

import math

import numpy as np

import flow_model
from live_client import FIELDS, LABELS

# These are synthetic scenarios supported by the original model vocabulary.
ENV = (
    ("clear", "dry road"),
    ("rain", "wet road"),
    ("patches of fog above the road", "damp pavement"),
    ("overcast with good visibility", "partly slushy lanes"),
    ("good visibility", "ice on pavement"),
    ("heavy rainfall and reduced visibility", "puddles by shoulder"),
    ("visibility near zero in fog", "wet road"),
)
ENV_NAMES = ("Dry", "Rain", "Mist", "Slush", "Ice", "Heavy rain", "Dense fog")
FLOW = (
    ("urban", "moderate", "none"),
    ("urban", "high", "none"),
    ("highway", "low", "none"),
    ("urban", "moderate", "blocked lane"),
)
WIDTH = 9
AXIS = np.arange(-(WIDTH // 2), WIDTH // 2 + 1, dtype=float)
GRID = np.array([(x, y) for y in AXIS[::-1] for x in AXIS])
R = np.linalg.norm(GRID, axis=1) / math.sqrt(32)
DIST = np.linalg.norm(GRID[:, None, :] - GRID[None, :, :], axis=2)
LOCAL = (DIST == 1).astype(float)
FAR = np.where(DIST >= 3, np.exp(-DIST / 2.5), 0.0)
FAR *= 4 / FAR.sum(1).max()
TIMES = np.linspace(0.6, 5.4, 9)


def scenarios():
    return [
        dict(zip(FIELDS, (r, w, t, o, s), strict=True))
        for w, s in ENV
        for r, t, o in FLOW
    ]


def state(city, peak, night, damp):
    """Ry and controlled-X gates on four simulated qubits launch 16 approach modes."""
    amplitudes = np.ones(1)
    for feature in (city, peak, night, damp):
        angle = math.pi / 2 + (feature - 0.5) * 0.86
        amplitudes = np.kron(amplitudes, [math.cos(angle / 2), math.sin(angle / 2)])
    ids = np.arange(16)
    for i in range(3):
        amplitudes = amplitudes[ids ^ (((ids >> i) & 1) << (i + 1))]
    ring = np.arange(16) * math.pi / 8
    sites = np.rint(4 * np.c_[np.cos(ring), np.sin(ring)])
    initial = np.zeros(len(GRID))
    initial[np.argmin(np.linalg.norm(sites[:, None, :] - GRID, axis=-1), axis=1)] = (
        amplitudes
    )
    return initial


def walk(initial, potential, coupling):
    """Unitary evolution under a real symmetric graph Hamiltonian, in simulation steps."""
    if not math.isfinite(coupling) or not 0 <= coupling <= 2:
        raise ValueError("Coupling must be between 0 and 2")
    edges = LOCAL + coupling * FAR
    values, vectors = np.linalg.eigh(np.diag(edges.sum(1) + potential) - edges)
    modes = (vectors.T @ initial)[:, None] * np.exp(-1j * values[:, None] * TIMES)
    occupancy = np.abs(vectors @ modes) ** 2
    if not np.allclose(occupancy.sum(0), 1, atol=1e-10, rtol=0):
        raise ValueError("Lattice mass check failed")
    mass = occupancy.mean(1)
    return mass / mass.sum()


def factors(place, utc):
    local, clock = place.clock(utc)
    hour = local.hour + local.minute / 60
    # Scenario parameters are deliberately explicit. These are not empirical frequencies.
    city = (
        0.5
        if place.people is None
        else float(np.clip((math.log10(max(place.people, 1)) - 3) / 3.5, 0, 1))
    )
    peak = max(math.exp(-0.5 * ((hour - h) / 1.7) ** 2) for h in (8.0, 17.5))
    peak *= 0.52 if local.weekday() >= 5 else 1
    night = 0.5 + 0.5 * math.cos(hour * math.pi / 12)
    season = math.cos((local.timetuple().tm_yday - 15) * 2 * math.pi / 365.25)
    cold = np.clip((abs(place.lat) - 22) / 36, 0, 1) * (
        0.52 + 0.48 * season * (1 if place.lat >= 0 else -1)
    )
    return local, clock, city, peak, night, float(cold)


def prior(night, cold):
    raw = np.array(
        [
            0.68,
            0.135,
            0.05 + 0.05 * night,
            0.005 + 0.105 * cold,
            0.003 + 0.09 * cold,
            0.026,
            0.006 + 0.012 * night,
        ]
    )
    return raw / raw.sum()


def from_station(report):
    """Allocate nearby airport evidence to multiple plausible road scenarios."""
    wx = report["weather_code"]
    vis = report["visibility_mi"]
    temp = report["temp_c"]
    if "FZ" in wx or "PL" in wx:
        raw = [0.02, 0.08, 0.07, 0.17, 0.54, 0.01, 0.11]
    elif "SN" in wx or "SG" in wx:
        raw = [0.02, 0.04, 0.1, 0.56, 0.20, 0.01, 0.07]
    elif "RA" in wx or "DZ" in wx:
        if temp is not None and temp <= 1:
            raw = [0.03, 0.24, 0.08, 0.15, 0.45, 0.04, 0.01]
        elif "+RA" in wx or "TS" in wx:
            raw = [0.02, 0.21, 0.08, 0, 0, 0.68, 0.01]
        else:
            raw = [0.055, 0.77, 0.1, 0, 0, 0.065, 0.01]
    elif "FG" in wx or "BR" in wx or (vis is not None and vis < 3):
        raw = [0.06, 0.12, 0.69, 0.01, 0.02, 0.02, 0.08]
    elif temp is not None and temp <= 1:
        raw = [0.64, 0.065, 0.07, 0.08, 0.13, 0.005, 0.01]
    else:
        raw = [0.915, 0.048, 0.025, 0, 0, 0.01, 0.002]
    mix = np.array(raw)
    if vis is not None and vis <= 0.25:
        mix = mix * 0.36
        mix[-1] += 0.64
    return mix / mix.sum()


def field(place, now, stations, coupling=0.85):
    local, clock, city, peak, night, cold = factors(place, now)
    base = prior(night, cold)
    exposure = np.tile(base, (len(GRID), 1)) * 0.35
    for report in stations:
        offset = np.array((report["east_km"], report["north_km"]))
        km = np.linalg.norm(GRID - offset, axis=1)
        influence = np.exp(-km / 25 - report["age_min"] / 80)
        exposure += influence[:, None] * from_station(report)
    exposure /= exposure.sum(1, keepdims=True)
    damp = 1 - exposure[:, 0]
    # Four approach archetypes. No real roadway, traffic count or blockage is asserted.
    features = np.array(
        [[city, peak, night, r, d, 0] for r, d in zip(R, damp, strict=True)]
    )
    crowd = flow_model.heuristic(features)[:, 1]
    init = state(city, peak, night, damp.mean())
    potential = 1.5 * R + 0.8 * crowd + 0.75 * damp
    local_mass = walk(init, potential, 0)
    mass = walk(init, potential, coupling) if coupling else local_mass

    roads = flow_model.conditional(city, peak, night, R, mass)
    local_roads = (
        flow_model.conditional(city, peak, night, R, local_mass) if coupling else roads
    )

    def mix(m, conditional):
        return np.einsum("n,ni,enij->eij", m, exposure, conditional)

    joints = mix(mass, roads)
    return {
        "local_joint": mix(local_mass, local_roads).mean(0),
        "joint": joints.mean(0),
        "members": joints,
        "mass": mass,
        "local_mass": local_mass,
        "roads": roads.mean(0),
        "exposure": exposure,
        "at": local.isoformat(timespec="minutes"),
        "clock": clock,
        "coupling": coupling,
    }


def decision(probabilities):
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.isclose(probabilities.sum(), 1, atol=1e-5)
    ):
        raise ValueError("Invalid scenario distribution")
    p = probabilities / probabilities.sum()
    return {
        "label": LABELS[int(np.searchsorted(p.cumsum(), 0.5, side="right"))],
        "scores": dict(zip(LABELS, p.tolist(), strict=True)),
    }


def integrate(plan, probabilities):
    matrix = np.asarray(probabilities, dtype=float).reshape(len(ENV), len(FLOW), 3)
    if (
        not np.isfinite(matrix).all()
        or (matrix < 0).any()
        or not np.allclose(matrix.sum(2), 1, atol=1e-5)
    ):
        raise ValueError("Invalid model answers")
    matrix /= matrix.sum(2, keepdims=True)

    def mix(approaches):
        return decision(np.einsum("ij,ijk->k", approaches, matrix))

    nonlocal_result = mix(plan["joint"])
    local_result = mix(plan["local_joint"])
    members = np.einsum("eij,ijk->ek", plan["members"], matrix)
    members /= members.sum(1, keepdims=True)

    def entropy(p):
        return -(p * np.log2(np.clip(p, 1e-15, 1))).sum(-1)

    total = entropy(members.mean(0))
    disagreement = max(0.0, float(total - entropy(members).mean()))
    exposure = np.einsum(
        "ni,nij,ijk,k->n", plan["exposure"], plan["roads"], matrix, [0, 0.5, 1]
    )
    return {
        "nonlocal": nonlocal_result,
        "queue_checkpoint": flow_model.DIGEST,
        "risk_entropy_bits": float(total),
        "member_disagreement_bits": disagreement,
        "member_bands": [decision(m)["label"] for m in members],
        "local": local_result,
        "local_time": plan["at"],
        "clock": plan["clock"],
        "coupling": plan["coupling"],
        "mass": plan["mass"].round(8).tolist(),
        "cell_score": exposure.round(6).tolist(),
        "occupancy_shift": float(abs(plan["mass"] - plan["local_mass"]).sum() / 2),
        "environment_weights": dict(
            zip(ENV_NAMES, plan["joint"].sum(1).tolist(), strict=True)
        ),
        "grid_width": WIDTH,
        "spacing_km": 1,
        "modes": 16,
        "ticks": len(TIMES),
    }
