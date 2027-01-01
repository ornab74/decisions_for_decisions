"""Numerical toy universe. All arrivals and states are simulated locally in NumPy."""

import math

import numpy as np

from grid_spec import digest

RELAYS = 192
SHELL_KM = 149597870.7
BANDS_MEV = (0.1, 0.5, 1.5)


def entropy(p):
    p = np.asarray(p)
    return float(-np.sum(p * np.log2(np.maximum(p, 1e-30))))


def shell(ctx, *, drop=False, drift=0.0, corrupt=False):
    """Fibonacci collectors on a hypothetical 1 AU shell. Counts are arbitrary inputs."""
    if not math.isfinite(drift) or abs(drift) > 1:
        raise ValueError("Invalid fractional gain drift")
    rng = np.random.default_rng([ctx["seed"], 778])
    index = np.arange(RELAYS)
    z = 1 - 2 * (index + 0.5) / RELAYS
    angle = index * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(1 - z * z)
    xyz = np.stack((r * np.cos(angle), r * np.sin(angle), z), 1)
    # Correlated flares with spectral hardening, in three arbitrary count bins.
    normal = rng.normal(size=3)
    flare = np.maximum(xyz @ (normal / np.linalg.norm(normal)), 0) ** 7
    flux = np.array([40.0, 15.0, 3.0]) * (1 + flare[:, None] * [2.0, 3.0, 6.0])
    counts = rng.poisson(flux).astype(float) * (1 + drift)
    if corrupt:
        counts[::7] *= 1000
    live = (rng.random(RELAYS) > 0.06) & (counts.max(1) < 400)
    if drop:
        live[:] = False
    ll = np.radians(np.array(ctx["path"][1:]))
    lat, lon = ll.T
    vec = np.stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), 1
    )
    # Time multiplex synthetic addresses around the shell. No sky observations.
    phase = np.arange(len(ll)) * 2.399963
    vec[:, 0] = np.cos(lat) * np.cos(lon + phase)
    vec[:, 1] = np.cos(lat) * np.sin(lon + phase)
    scores = vec @ xyz.T
    scores[:, ~live] = -np.inf
    ids = scores.argmax(1)
    energy = counts @ BANDS_MEV
    exposure = energy[ids] if live.any() else np.zeros(len(ll))
    lag = np.full(len(ll), SHELL_KM / 299792.458)
    # A toy visibility parameter, not a photon-to-hardware transfer function.
    visibility = np.exp(-0.002 * exposure) * 0.96 if live.any() else np.zeros(len(ll))
    return {
        "shell_km": SHELL_KM,
        "relays": RELAYS,
        "energy_mev": list(BANDS_MEV),
        "active": int(live.sum()),
        "counts_sha256": digest(counts.tolist()),
        "channel": "simulated Werner pairs",
        "one_way_min_s": float(lag[0]),
        "addresses": ids.tolist() if live.any() else [],
        "visibility": visibility.tolist(),
        "energy_per_window": exposure.tolist(),
        "provenance": "SIMULATED",
    }


def bell(v, seed, shots=4096):
    """CHSH correlators on independent copies of a Werner pair, never a data link."""
    if not 0 <= v <= 1 or type(shots) != int or shots < 1:
        raise ValueError("Invalid Bell model")
    rng = np.random.default_rng(seed)
    expected = v * np.array([1, 1, 1, -1]) / np.sqrt(2)
    a = 2 * rng.integers(0, 2, (4, shots)) - 1
    b = a * np.where(rng.random((4, shots)) < (1 + expected[:, None]) / 2, 1, -1)
    return {
        "analytic": float(2 * np.sqrt(2) * v),
        "sampled": float(np.dot((a * b).mean(1), [1, 1, 1, -1])),
        "shots_per_setting": shots,
        "local_mean_max": float(np.abs(np.r_[a.mean(1), b.mean(1)]).max()),
        "teleportation_fidelity": (1 + v) / 2,
        "qfi_phase": 8 * v * v / (1 + v),
        "mutual_information_bits": 2 - entropy([(1 + 3 * v) / 4] + [(1 - v) / 4] * 3),
    }


def evolve(base, links, visibility, focus=None, *, coherent=False):
    """Five-qubit site register, one amplitude per section. Mid-circuit dephasing."""
    n = len(base)
    v = np.asarray(visibility)
    focus = np.zeros(n) if focus is None else np.asarray(focus)
    if (
        n != 32
        or v.shape != (n,)
        or focus.shape != (n,)
        or not np.isfinite([v, focus]).all()
        or np.any((v < 0) | (v > 1))
    ):
        raise ValueError("Expected 32 valid channel visibilities and phase offsets")
    if coherent:
        v = np.ones(n)
    # Local chain plus distant hub adjacency. Its symmetric Laplacian is Hermitian.
    adj = (np.abs(np.subtract.outer(np.arange(n), np.arange(n))) == 1).astype(float)
    adj += 0.85 * (links + links.T) / 2
    potential = base[:, 0] + 0.7 * base[:, 2] + base[:, 7] + focus
    h = np.diag(adj.sum(1) + potential) - adj
    e, basis = np.linalg.eigh(h)
    unitary = (basis * np.exp(-0.64j * e)) @ basis.T
    psi = np.sqrt(0.02 + base[:, 1]) * np.exp(1j * np.pi * (base[:, 2] + focus))
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    transition = np.eye(n, dtype=complex)
    damp = np.sqrt(np.outer(v, v))
    np.fill_diagonal(damp, 1.0)
    for _ in range(5):
        rho = (unitary @ rho @ unitary.conj().T) * damp
        transition = unitary @ transition
    prob = rho.diagonal().real.copy()
    values = np.linalg.eigvalsh(rho)
    if (
        min(values) < -1e-8
        or not np.isclose(prob.sum(), 1.0)
        or not np.allclose(rho, rho.T.conj())
    ):
        raise RuntimeError("Invalid density matrix")
    # Coherent transition weights plus measured site intensity gate the graph.
    distant = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) >= 4
    jump = abs(transition) ** 2 * distant
    kernel = jump * (0.2 + prob * n) * np.sqrt(np.outer(v, v))
    kernel = kernel / np.maximum(kernel.sum(1, keepdims=True), 1e-12)
    fraction = 0.55 * v[:, None]
    transport = (1 - fraction) * links + fraction * kernel
    # Partial traces split the 5-bit address into 2 zone bits and 3 site bits.
    joint = rho.reshape(4, 8, 4, 8)

    def vn(x):
        return entropy(np.maximum(0, np.linalg.eigvalsh(x)))

    info = (
        vn(np.trace(joint, axis1=1, axis2=3))
        + vn(np.trace(joint, axis1=0, axis2=2))
        - vn(rho)
    )
    # The trace norm of the partial transpose witnesses nonseparability.
    pt = joint.transpose(2, 1, 0, 3).reshape(n, n)
    data = {
        "probability": prob.tolist(),
        "entropy_bits": vn(rho),
        "readout_bits": entropy(prob),
        "zone_site_information_bits": float(info),
        "negativity": float((abs(np.linalg.eigvalsh(pt)).sum() - 1) / 2),
        "purity": float(np.square(values).sum()),
        "coherence_l1": float(np.abs(rho).sum() - 1),
        "unitary_error": float(np.max(abs(unitary @ unitary.conj().T - np.eye(n)))),
        "kernel_sha256": digest(transport.round(10).tolist()),
    }
    return transport, data
