"""Three candidate paths through a shared synthetic terrain, in A-to-B coordinates."""

import numpy as np

from grid_spec import digest
from route_world import N, bounded, inverse, point, surface

WIDTH, HEIGHT = 257, 193
MID = HEIGHT // 2
POLICIES = ("Direct", "Relief", "Bypass")


def fields(ctx):
    # Spectral synthesis at four wavelengths, aligned to the A->B axis.
    rng = np.random.default_rng(int(digest(ctx)[:16], 16))
    y, x = np.mgrid[-MID : MID + 1, 0:WIDTH]

    def texture():
        f = np.zeros_like(x, dtype=float)
        for scale in (72, 34, 17, 8):
            for _ in range(3):
                a, b, c = rng.uniform(-np.pi, np.pi, 3)
                f += np.sin((a * x + b * y) / scale + c) * scale**0.3
        return bounded(0.5 + 0.22 * (f - f.mean()) / max(f.std(), 1e-6))

    elevation = texture()
    gy, gx = np.gradient(elevation)
    slope = bounded(14 * np.hypot(gx, gy))
    rain = bounded(0.65 * texture() + 0.35 * (1 - elevation))
    density = texture()
    # Synthetic river and three bridge windows, barriers are impassable.
    center = 126 + np.rint(12 * np.sin(y / 27 + rng.random() * 6)).astype(int)
    water = abs(x - center) < 3
    bridge = water & (abs((y + 52 // 2) % 52 - 52 // 2) < 6)
    return elevation, slope, rain, density, water, bridge


def solve(cost):
    """Shortest directed path with a turn cost, in state (row, previous heading)."""
    steps = np.arange(-2, 3)
    prev = np.full((HEIGHT, len(steps)), np.inf)
    prev[MID, 2] = 0
    rows = np.arange(HEIGHT)[:, None] - steps
    invalid = (rows < 0) | (rows >= HEIGHT)
    rows = np.clip(rows, 0, HEIGHT - 1)
    turn = 0.55 * (steps[:, None] - steps) ** 2
    length = np.hypot(1, steps)
    parents = np.empty((WIDTH, HEIGHT, len(steps)), dtype=np.int8)
    for x in range(1, WIDTH):
        menu = prev[rows] + turn
        parents[x] = menu.argmin(-1)
        prev = menu.min(-1) + cost[:, x, None] * length
        prev[invalid] = np.inf
    if not np.isfinite(prev[MID]).any():
        raise ValueError("No feasible synthetic corridor")
    j = prev[MID].argmin()
    ys = np.empty(WIDTH, dtype=int)
    ys[-1] = MID
    for x in range(WIDTH - 1, 0, -1):
        ys[x - 1] = ys[x] - steps[j]
        j = parents[x, ys[x], j]
    return ys


def project(ctx, ys):
    a, b = ctx["path"][0], ctx["path"][-1]
    distance, heading = inverse(a, b)
    points = [a]
    for i in range(1, N):
        mid = point(*a, heading, i * distance / N)
        _, angle = inverse(mid, b)
        points.append(
            point(*mid, angle + np.pi / 2, (ys[i * 8] - MID) * distance / (WIDTH - 1))
        )
    return [*points, b]


def build(ctx):
    elevation, slope, rain, density, water, bridge = fields(ctx)
    y = np.arange(HEIGHT)[:, None]
    overlap = np.zeros_like(slope)
    paths = []
    for i, cost in enumerate(
        (
            0.5 + slope + 0.55 * density,
            0.6 + 2.8 * slope + 0.7 * rain,
            0.8 + 2.4 * density + rain,
        )
    ):
        cost += 0.6 * abs(y - MID) / MID + overlap
        cost[water & ~bridge] = np.inf
        route = solve(cost)
        overlap += 4 * np.exp(-(((y - route) / 17) ** 2))
        paths.append(route)
    return (elevation, slope, rain, density, water, bridge), paths


def corridor(ctx, maps, ys):
    _, slope, rain, density, _, bridge = maps
    route = project(ctx, ys)

    def section(layer):
        values = layer[ys[1:], np.arange(1, WIDTH)].reshape(N, -1)
        return values.mean(1)

    conditions = np.stack(
        [section(layer) for layer in (slope, rain, density, bridge)], 1
    )
    return route, surface(
        dict(ctx, path=route), terrain=conditions, shared_seed=int(digest(ctx)[:16], 16)
    )


def thumbnail(maps):
    elevation, _, _, density, water, bridge = maps
    values = (bounded(0.55 * elevation + 0.45 * density) * 7).astype(int)
    values[water] = 8
    values[bridge] = 9
    return values[::4, ::4].tolist()
