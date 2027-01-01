"""Route v2: keep the target world fixed, extract the full 48-draw margin distribution."""

import numpy as np

DRAWS = 48
THRESHOLD = 0.75


def summarize(samples):
    """Batch of independent probes. Preserve all 48 margins and all 30 windows."""
    if samples.shape[-3:] != (DRAWS, 32, 6):
        raise ValueError("Expected 48 futures on 32 sections and 6 event channels")
    z = np.sort(samples, axis=-1)[..., -2:].mean(-1)
    wins = (z[..., :-2] + z[..., 1:-1] + z[..., 2:]) / 3
    peaks = wins.max(-1)
    # No labels or independent audit draws can enter any estimator.
    return (
        np.sort(peaks, axis=-1),
        np.stack(
            (wins.mean(-2), wins.std(-2), (wins >= THRESHOLD).mean(-2), wins.max(-2)),
            axis=-1,
        ),
        samples.mean(-3),
    )


def labels(samples):
    from route_world import burden

    return (burden(samples) >= THRESHOLD).mean()


def wave(base, links, vis, prob, feedback=None):
    """13-qubit pure probe over source × physical channel × receiver. No change to the teacher."""
    b = np.asarray(base)
    if b.shape != (32, 8) or not all(
        np.isfinite(m).all() for m in (b, links, vis, prob)
    ):
        raise ValueError("Invalid probe input")
    # 32 source sections x 8 physical channels x 32 receiving sections.
    i = np.arange(32)
    near = np.exp(-np.abs(i[:, None] - i[None, :]) / 2)
    coupling = near + 4 * links
    p = np.asarray(prob)
    bias = np.zeros(32) if feedback is None else np.asarray(feedback)
    delta = b[:, :, None] - b.T[None, :, :]
    psi = np.sqrt(
        (p[:, None, None] + 0.001)
        * (0.05 + b[:, :, None])
        * (0.03 + coupling[:, None, :])
    )
    psi = psi / np.linalg.norm(psi)
    phase = np.exp(
        1j
        * np.pi
        * (
            delta
            + coupling[:, None, :] * 0.25
            + bias[None, None, :]
            + 1
            - np.asarray(vis)[:, None, None]
        )
    )
    # Split-step propagation on the product lattice. Every multiplier has unit modulus.
    f = 2 * np.pi * np.fft.fftfreq(32)
    g = 2 * np.pi * np.fft.fftfreq(8)
    spectrum = np.exp(
        -0.71j
        * (
            np.cos(f[:, None, None])
            + 0.5 * np.cos(g[None, :, None])
            + np.cos(f[None, None, :])
        )
    )
    for _ in range(6):
        psi = np.fft.ifftn(np.fft.fftn(psi * phase) * spectrum)
    intensity = abs(psi) ** 2
    if abs(intensity.sum() - 1) > 1e-6:
        raise RuntimeError("Probe mass error")
    site = intensity.sum((0, 1))
    state = psi.reshape(-1, 32)
    density = state.conj().T @ state
    # Local off-diagonal coherence and channel readout per receiver.
    coherence = np.sum(abs(density), axis=0) - site
    distant = (intensity.sum(1) * (abs(i[:, None] - i) >= 4)).sum(0)
    return np.column_stack(
        [site * 32, distant * 32, coherence, intensity.sum(0).T * 256]
    )


def route_inputs(base, links, vis, prob):
    b = np.asarray(base)
    # Keep the ordered 32-section signal and its long-edge context.
    physical = np.column_stack([b, links @ b, vis, prob])
    return np.column_stack([physical, wave(b, links, vis, prob)]).astype(np.float32)


def distribution(m):
    """Empirical CDF and distances around the decision boundary, no reference labels."""
    x = m - 0.75
    smooth = [(1 / (1 + np.exp(-x / h))).mean(-1) for h in (0.012, 0.024, 0.048)]
    return np.stack(
        [
            (x >= 0).mean(-1),
            *smooth,
            x.mean(-1),
            x.std(-1),
            *(x[..., j] for j in (1, 5, 11, 23, 35, 42, 46)),
        ],
        -1,
    )


def design(physical, margins, windows, events):
    """One vector per route and one specialist descriptor per event.
    Input dimensions: path, repeat, section (if applicable), channel.
    """
    # Prioritize contiguous bottlenecks without discarding the rest of the path.
    w = windows[..., 0]
    weight = np.exp(19 * (w - w.max(-1, keepdims=True)))
    weight /= weight.sum(-1, keepdims=True)
    loc = (physical[:, :-2] + physical[:, 1:-1] + physical[:, 2:]) / 3
    exposure = weight @ loc
    mean = np.broadcast_to(loc.mean(1)[:, None], exposure.shape)
    field = np.concatenate([mean[..., :18], exposure[..., :18]], -1)
    probe = np.concatenate([mean[..., 18:], exposure[..., 18:]], -1)
    win = np.concatenate(
        [
            windows.mean(-2),
            windows.std(-2),
            windows.max(-2),
            (weight[..., None] * windows).sum(-2),
        ],
        -1,
    )
    span = (events[..., :-2, :] + events[..., 1:-1, :] + events[..., 2:, :]) / 3
    focus = np.stack(
        [
            events.mean(-2),
            events.std(-2),
            events.max(-2),
            span.max(-2),
            (span * weight[..., None]).sum(-2),
            (span * windows[..., 2, None]).mean(-2),
        ],
        -1,
    )
    pooled = np.concatenate(
        [
            distribution(margins),
            win,
            field,
            focus[..., 0],
            focus[..., 3],
            focus[..., 4],
        ],
        -1,
    )
    return pooled, probe, focus
