"""Spatial initialization shared by the grid encoder and historical experiments.

These functions describe initial conditions only. The destination model calls
walk with zero direct long edges. Graph coupling is an attention intervention.
"""

import math

import numpy as np

WIDTH = 9
AXIS = np.arange(-(WIDTH // 2), WIDTH // 2 + 1, dtype=float)
GRID = np.array([(x, y) for y in AXIS[::-1] for x in AXIS])
R = np.linalg.norm(GRID, axis=1) / math.sqrt(32)
DIST = np.linalg.norm(GRID[:, None, :] - GRID[None, :, :], axis=2)
LOCAL = (DIST == 1).astype(float)
FAR = np.where(DIST >= 3, np.exp(-DIST / 2.5), 0.0)
FAR *= 4 / FAR.sum(1).max()
TIMES = np.linspace(0.6, 5.4, 9)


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
