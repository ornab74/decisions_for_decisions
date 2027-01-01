"""Historical v1/v2 scenario experiment. Excluded from the v3 application."""

import numpy as np

import flow_model
from grid_priors import (
    GRID,
    TIMES,
    WIDTH,
    R,
    factors,
    from_station,
    prior,
    state,
    walk,
)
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


def scenarios():
    return [
        dict(zip(FIELDS, (r, w, t, o, s), strict=True))
        for w, s in ENV
        for r, t, o in FLOW
    ]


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
