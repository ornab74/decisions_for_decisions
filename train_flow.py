"""Train and compare conditional queue weights on independent, screened simulations."""

import argparse
import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import flow_model as flow
import lattice
from selector import circuit
from simulate import ALT, FLOW, GROUND, OBJECT, ROAD, SKY, feasible, targets

COUNTS = {"train": 16384, "dev": 3072, "test": 4096, "stress": 2048}
DRAWS = {"train": 48, "dev": 96, "test": 192, "stress": 192}
SEEDS = {"train": 7601, "dev": 7602, "test": 7603, "stress": 7604}
N_MEMBERS = 5


def diverse_seeds():
    """Mix timing variation with OS randomness. No host data is a hazard feature."""
    src = np.arange(262144, dtype=np.float64)
    dest = np.empty_like(src)
    table = []
    for i in range(128):
        t0 = time.perf_counter_ns()
        _ = sum(j * j for j in range(128 + (i % 3)))
        t1 = time.perf_counter_ns()
        np.copyto(dest, src)
        t2 = time.perf_counter_ns()
        table.append((t1 - t0, t2 - t1))
    timing = np.array(table, dtype=np.uint64)
    os_words = np.frombuffer(secrets.token_bytes(32), dtype="<u4")
    root = np.random.SeedSequence([*os_words, *timing.ravel()])
    streams = root.spawn(N_MEMBERS)
    seeds = []
    entropies = []
    for stream in streams:
        a, b = map(int, stream.generate_state(2))
        shots, h = circuit(a, 256)
        entropies.append(h)
        seeds.append(int(np.random.SeedSequence([b, *shots]).generate_state(1)[0]))
    if len(set(seeds)) != N_MEMBERS:
        raise RuntimeError("Duplicate ensemble seeds")
    return seeds, {
        "timing_pairs": len(table),
        "distinct_cpu_timings": len(set(timing[:, 0])),
        "distinct_ram_copy_timings": len(set(timing[:, 1])),
        "os_random_bytes": 32,
        "mean_circuit_shannon_bits": float(np.mean(entropies)),
        "note": "Simulation randomness only. Variation counts do not estimate physical entropy.",
    }


def scenario_targets():
    out = []
    for s in lattice.scenarios():
        key = []
        for value, variants, rows in zip(
            [
                s["weather"],
                s["sensor_notes"],
                s["traffic"],
                s["obstacles"],
                s["road_type"],
            ],
            ALT,
            [SKY, GROUND, FLOW, OBJECT, ROAD],
            strict=True,
        ):
            index = {t[0]: i for i, t in enumerate(rows)}
            index.update({t: i for i, t in enumerate(variants)})
            key.append(index[value])
        if not feasible(tuple(key)):
            raise ValueError("Scenario screen returned NO")
        out.append(targets(key)[0])
    return np.eye(3)[np.array(out).reshape(len(lattice.ENV), 4)]


def make(split):
    """Sample a family of six-minute queues. The outcome is a frequency across rollouts."""
    rng = np.random.default_rng(SEEDS[split])
    n, draws = COUNTS[split], DRAWS[split]
    x = rng.uniform(size=(n, 6))
    weather = rng.integers(len(flow.STRESS), size=n)
    x[:, 4] = flow.STRESS[weather]
    y = queue_trials(x, draws, rng, shift=split == "stress")
    yes = (
        np.isfinite(x).all(1)
        & (x >= 0).all(1)
        & (x <= 1).all(1)
        & np.isfinite(y).all(1)
        & np.isclose(y.sum(1), 1)
        & (y >= 0).all(1)
        & (y <= 1).all(1)
    )
    if not yes.all() or len(np.unique(x, axis=0)) != n:
        raise ValueError("Invalid simulated input. Screening returned NO.")
    return x.astype("f"), y.astype("f"), weather


def queue_trials(x, draws, rng, *, shift=False):
    """Generate outcomes independent of any fitted ensemble or classifier."""
    city, peak, night, r, stress, pressure = x.T[:, :, None]
    # Conditional saturation flow, arrivals and bottlenecks are assumptions.
    # The stress holdout has shifted demand, capacity and obstruction incidence.
    shape = (len(x), draws)
    highway = rng.random(shape) < (
        0.085 + 0.39 * r + 0.09 * (1 - city) + 0.04 * pressure
    )
    blockage = rng.random(shape) < (
        0.006 + 0.023 * stress + 0.009 * peak + 0.009 * pressure
    ) * (1.7 if shift else 1.0)
    factor = rng.lognormal(-0.5 * 0.18**2, 0.18, shape)
    arrival = (
        (1.6 + 3.3 * city + (3.1 + 5.6 * city) * peak + 1.4 * pressure)
        * (1 - 0.4 * night)
        * (1 - 0.20 * r)
        * factor
    )
    capacity = (
        (7.9 + 1.8 * r + city) * (1 - 0.38 * stress) * rng.uniform(0.83, 1.17, shape)
    )
    if shift:
        arrival *= 1.14
        capacity *= 0.9
    backlog = rng.poisson(0.55 + city * peak * 4, shape)
    jam = np.zeros(shape, dtype=int)
    for _ in range(6):
        arrivals = rng.poisson(arrival)
        departures = rng.poisson(capacity)
        backlog = np.maximum(0, backlog + arrivals - departures)
        jam += backlog >= 6
    flow_class = np.where(blockage, 3, np.where(jam >= 3, 1, np.where(highway, 2, 0)))
    return np.stack([(flow_class == k).mean(1) for k in range(4)], axis=1)


def fit(seed, data):
    (x, y, _), (vx, vy, _) = data["train"], data["dev"]
    x, y, vx, vy = map(torch.from_numpy, (x, y, vx, vy))
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    net = nn.Sequential(
        nn.Linear(6, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 4)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.012, weight_decay=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 32, eta_min=0.001)
    # Bayesian bootstrap across contexts. Each row contains all 48 queue draws.
    weight = torch.tensor(generator.exponential(size=len(x)), dtype=torch.float32)
    weight /= weight.mean()
    best = float("inf")
    for _ in range(32):
        for ix in torch.randperm(len(x)).split(512):
            opt.zero_grad(set_to_none=True)
            losses = -(net(2 * x[ix] - 1).log_softmax(1) * y[ix]).sum(1)
            loss = (losses * weight[ix]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        with torch.no_grad():
            dev = -(net(2 * vx - 1).log_softmax(1) * vy).sum(1).mean().item()
            if dev < best:
                state = {
                    k: v.detach().numpy().copy() for k, v in net.state_dict().items()
                }
                best = dev
    return state


def nll(p, y):
    return float(-(y * np.log(np.clip(p, 1e-9, 1))).sum(1).mean())


def ensemble(seeds, data):
    members = [fit(s, data) for s in seeds]
    params = {}
    for i in range(3):
        params[f"w{i + 1}"] = np.stack([m[f"{i * 2}.weight"].T for m in members])
        params[f"b{i + 1}"] = np.stack([m[f"{i * 2}.bias"][None] for m in members])
    x, y, _ = data["dev"]
    candidates = []
    for t in np.linspace(0.85, 1.15, 61):
        params["temp"] = np.array([t], dtype="f")
        candidates.append((nll(flow.probability(x, params).mean(0), y), t))
    params["temp"] = np.array([min(candidates)[1]], dtype="f")
    return flow.validate(params)


def scores(p, y, weather):
    index = np.arange(len(p))
    truth = scenario_targets()[weather]
    mapped = np.einsum("nk,nkj->nj", p, truth)
    reference = np.einsum("nk,nkj->nj", y, truth)
    median = (np.cumsum(mapped, axis=1) <= 0.50).sum(1)
    correct = reference[index, median]
    absolute = (reference * np.abs(np.arange(3)[None, :] - median[:, None])).sum(1)
    return {
        "flow_log_loss": nll(p, y),
        "flow_accuracy": float(y[index, p.argmax(1)].mean()),
        "flow_brier": float((1 - 2 * (p * y).sum(1) + (p * p).sum(1)).mean()),
        "simulator_risk_log_loss": nll(mapped, reference),
        "simulator_risk_accuracy": float(correct.mean()),
        "simulator_risk_mae": float(absolute.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--replay", type=Path, help="Reuse the recorded bootstrap seeds"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.replay:
        original = json.loads(args.replay.read_text())
        seeds, diagnostics = original["seeds"], original["diversity"]
    else:
        seeds, diagnostics = diverse_seeds()
    data = {k: make(k) for k in COUNTS}
    if len(np.unique(np.concatenate([v[0] for v in data.values()]), axis=0)) != sum(
        COUNTS.values()
    ):
        raise ValueError("Overlapping contexts")
    print("Screened", COUNTS, "independent simulated contexts", flush=True)
    fixed = ensemble([100 + i for i in range(N_MEMBERS)], data)
    print("Trained fixed control", flush=True)
    model = ensemble(seeds, data)
    path = args.out / "weights.npz"
    np.savez(path, **model)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {
        "training": "SIMULATED",
        "seeds": seeds,
        "diversity": diagnostics,
        "contexts": COUNTS,
        "rollouts_per_context": DRAWS,
        "screen": {"YES": sum(COUNTS.values()), "NO": 0},
        "parameters": sum(v.size for k, v in model.items() if k != "temp"),
        "temperature": model["temp"].item(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "sha256": digest,
        "target": "Flow state frequencies under six simulated one-minute arrival and discharge steps. Risk uses the fixed simulator mapping, not measured outcomes.",
    }
    for split in ("test", "stress"):
        x, y, w = data[split]
        learned = flow.probability(x, model)
        pred = {
            "heuristic": flow.heuristic(x),
            "train_mean": np.tile(data["train"][1].mean(0), (len(x), 1)),
            "fixed_ensemble": flow.probability(x, fixed).mean(0),
            "single_member": learned[0],
            "ensemble": learned.mean(0),
        }
        report[split] = {name: scores(probs, y, w) for name, probs in pred.items()}
        print(split, json.dumps(report[split]), flush=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Verified export", digest)


if __name__ == "__main__":
    main()
