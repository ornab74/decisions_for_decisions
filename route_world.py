"""Procedural surface patches and stochastic corridor dynamics. No sensor input."""

import itertools
import math
from datetime import UTC, datetime

import numpy as np

from grid_spec import clean_name, digest
from places import index, norm, resolve

N, SIDE, STEPS = 32, 21, 12
EVENTS = (
    "Queue spillback",
    "Abrupt braking",
    "Merge conflict",
    "Grip loss",
    "Short sightline",
    "Crossing conflict",
)
R = 6371.0088
PROTOCOL = "route-twin-v1"


def point(lat, lon, bearing, km):
    p, l = map(math.radians, (lat, lon))
    a = km / R
    q = math.asin(
        np.clip(
            math.sin(p) * math.cos(a) + math.cos(p) * math.sin(a) * math.cos(bearing),
            -1,
            1,
        )
    )
    m = l + math.atan2(
        math.sin(bearing) * math.sin(a) * math.cos(p),
        math.cos(a) - math.sin(p) * math.sin(q),
    )
    return [round(math.degrees(q), 7), round((math.degrees(m) + 180) % 360 - 180, 7)]


def inverse(a, b):
    x, y = map(math.radians, a)
    p, q = map(math.radians, b)
    h = (
        math.sin((p - x) / 2) ** 2
        + math.cos(p) * math.cos(x) * math.sin((q - y) / 2) ** 2
    )
    return 2 * R * math.asin(math.sqrt(min(1, max(0, h)))), math.atan2(
        math.sin(q - y) * math.cos(p),
        math.cos(x) * math.sin(p) - math.sin(x) * math.cos(p) * math.cos(q - y),
    )


def locate(text):
    """Allow a country after a town with or without a separating comma."""
    try:
        return resolve(text)
    except ValueError:
        if isinstance(text, str) and "," not in text and len(text) <= 256:
            countries = index()[1]
            words = text.split()
            for i in range(1, len(words)):
                country = " ".join(words[i:])
                if norm(country) in countries:
                    return resolve(" ".join(words[:i]) + ", " + country)
        raise


def scenario(destination, origin=None, at=None, seed=42):
    if type(seed) != int or not 0 <= seed < 2**32:
        raise ValueError("Use a 32-bit unsigned seed")
    at = at or datetime.now(UTC)
    if at.utcoffset() is None:
        raise ValueError("Include the UTC offset")
    city = locate(destination)
    local, kind = city.clock(at)
    b = [city.lat, city.lon]
    if origin:
        place = locate(origin)
        a = [place.lat, place.lon]
        source = "IMPORTED"
    else:
        # Conditional synthetic start, never inferred device coordinates.
        prng = np.random.default_rng([seed, 317])
        a = point(*b, prng.uniform(0, 2 * math.pi), prng.uniform(9, 30))
        source = "ASSUMED-IMPOSSIBLE"
    return geometry(a, b, clean_name(city.name), local, seed, source, kind)


def geometry(a, b, name, local, seed, origin_source, clock_kind):
    dist, theta = inverse(a, b)
    if not 0.25 <= dist <= 500:
        raise ValueError("Choose different endpoints between 250 m and 500 km apart.")
    anchors = [a]
    phase = np.random.default_rng([seed, 99]).uniform(0, 2 * math.pi)
    for i in range(1, N):
        f = i / N
        center = point(*a, theta, f * dist)
        _, heading = inverse(center, b)
        offset = (
            dist * 0.044 * math.sin(math.pi * f) * math.sin(4 * math.pi * f + phase)
        )
        anchors.append(point(*center, heading + math.pi / 2, offset))
    anchors.append(b)
    return {
        "protocol": PROTOCOL,
        "destination": name,
        "path": anchors,
        "origin_source": origin_source,
        "clock": local.isoformat(timespec="minutes"),
        "clock_kind": clock_kind,
        "seed": seed,
    }


def bounded(x):
    return np.clip(x, 0, 1)


def surface(ctx, terrain=None, shared_seed=None):
    """Evolve every approach tile in parallel. Patch joins use explicit corridor edges."""
    path = ctx["path"]
    km, bearing = np.array([inverse(a, b) for a, b in itertools.pairwise(path)]).T
    bend = bounded(abs(np.gradient(np.unwrap(bearing))) * 5)
    rng = np.random.default_rng(
        shared_seed if shared_seed is not None else int(digest(ctx)[:16], 16)
    )
    at = datetime.fromisoformat(ctx["clock"])
    # Scheduled arrival under a nominal 45 km/h approach.
    hour = (at.hour + at.minute / 60 + km.cumsum() / 45) % 24
    rush = np.exp(-(((hour - 8) / 2) ** 2)) + np.exp(-(((hour - 17.5) / 2.4) ** 2))
    night = bounded((abs(hour - 12) - 4.5) / 2.5)
    y, x = np.mgrid[-1 : 1 : complex(SIDE), -1 : 1 : complex(SIDE)]

    def field():
        # Shared climate, section gradients and fine texture.
        knots = rng.random(7)
        row = np.interp(np.linspace(0, 6, N), np.arange(7), knots)
        texture = rng.random((N, SIDE, SIDE))
        return bounded(
            0.5 * row[:, None, None]
            + 0.22 * texture
            + 0.28 * rng.random()
            + 0.13 * np.sin(4 * x + rng.random((N, 1, 1)) * 6) * np.cos(3 * y)
        )

    wet = bounded(1.6 * field() - 0.3)
    grade = field()
    urban = bounded(1.5 * field() - 0.26)
    if terrain is not None:
        slope, rain, density, bridge = (x[:, None, None] for x in terrain.T)
        wet = 0.67 * wet + 0.33 * rain
        grade = 0.45 * grade + 0.55 * slope
        urban = 0.45 * urban + 0.55 * density
    merge = bounded(urban * 0.65 + field() * 0.65 - 0.15)
    if terrain is not None:
        merge = bounded(merge + 0.4 * bridge)
    visibility = bounded(
        0.43 * wet + 0.39 * night[:, None, None] + 0.35 * field() - 0.08
    )
    flow = bounded(0.26 * urban + 0.31 * rush[:, None, None] + 0.63 * field() - 0.18)
    queue = bounded(0.75 * flow + 0.5 * field() - 0.15)
    cap = bounded(0.9 - 0.26 * wet - 0.23 * merge - 0.12 * grade)
    phase = rng.uniform(0, 6.28, (N, 1, 1))
    for t in range(STEPS):
        pad = np.pad(queue, ((0, 0), (1, 1), (1, 1)), mode="edge")
        incoming = pad[:, :-2, 1:-1]
        adjacent = (pad[:, 1:-1, :-2] + pad[:, 1:-1, 2:]) * 0.5
        signal = 0.78 + 0.22 * np.cos(phase + y * 3 + t * 1.5)
        queue = bounded(
            0.52 * queue
            + 0.19 * incoming
            + 0.12 * adjacent
            + 0.38 * flow
            - 0.23 * cap * signal
        )

    def core(z):
        m = SIDE // 2
        return z[:, m - 2 : m + 3, m - 2 : m + 3].mean((1, 2))

    base = np.stack(
        [core(v) for v in (queue, flow, wet, visibility, grade, merge, urban)] + [bend],
        1,
    )
    # Non-adjacent sections are linked by synthetic shared demand and transfer hubs.
    ix = np.arange(N)
    hubs = rng.integers(0, 5, N)
    links = (hubs[:, None] == hubs[None, :]) * (abs(ix[:, None] - ix[None, :]) >= 4)
    weights = links * (0.1 + base[:, 1]) * np.exp(-abs(ix[:, None] - ix[None, :]) / 16)
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-9)
    return base, weights, km, queue


def draws(base, links, seed, count, *, coupled=True):
    """Matched random perturbations across the two graph arms. Shape draw, section, class."""
    rng = np.random.default_rng(seed)
    q0, flow, wet, fog, grade, merge, urban, turn = base.T

    def shock(scale):
        return scale * (
            rng.normal(size=(count, 1)) * 0.7 + rng.normal(size=(count, N)) * 0.7
        )

    demand = bounded(flow + shock(0.17))
    rain = bounded(wet + shock(0.18))
    sight = bounded(fog + 0.45 * (rain - wet) + shock(0.12))
    q = bounded(q0 + shock(0.08))
    peak = q.copy()
    braking = np.zeros_like(q)
    junction = bounded(merge + shock(0.13))
    for t in range(STEPS):
        upstream = np.column_stack((demand[:, 0], q[:, :-1]))
        downstream = np.column_stack((q[:, 1:], flow[-1] * np.ones(count)))
        far = q @ links.T if coupled else q
        delta = np.where(links.sum(1) > 0, far - q, 0)
        capacity = 0.73 - 0.18 * rain - 0.19 * junction - 0.12 * turn
        next_q = bounded(
            0.59 * q
            + 0.16 * upstream
            + 0.10 * downstream
            + 0.34 * demand
            - 0.18 * capacity
            + 0.19 * delta
            + shock(0.042)
        )
        braking = np.maximum(
            braking,
            0.92 * np.maximum(downstream - q, 0) + 0.82 * np.maximum(next_q - q, 0),
        )
        q = next_q
        peak = np.maximum(peak, q)
    speed = bounded(0.97 - 0.62 * q - 0.25 * urban + shock(0.1))
    crossing = bounded(urban + shock(0.23))
    return bounded(
        np.stack(
            [
                1.55 * peak - 0.49,
                1.55 * braking + 0.36 * speed + 0.27 * sight - 0.22,
                junction * (0.45 + demand) + 0.35 * speed - 0.24,
                rain * (0.28 + 0.84 * speed + 0.33 * turn) + 0.20 * grade - 0.13,
                sight * (0.4 + speed + 0.35 * turn) - 0.06,
                crossing * (0.14 + 0.62 * speed + 0.71 * demand) - 0.18,
            ],
            axis=-1,
        )
    )


def burden(values):
    """Peak rolling three-section mean of the two strongest event intensities per section."""
    pair = np.sort(values, axis=-1)[..., -2:].mean(-1)
    return ((pair[..., :-2] + pair[..., 1:-1] + pair[..., 2:]) / 3).max(-1)


def features(base, links, sample):
    return np.concatenate(
        (base, links @ base[:, :2], sample.mean(0), sample.std(0)), axis=1
    )


def aggregate(scores):
    z = np.sort(scores, axis=-1)[:, -2:].mean(-1)
    return np.r_[
        scores.mean(0), scores.max(0), z.mean(), z.std(), z.max(), burden(scores)
    ]
