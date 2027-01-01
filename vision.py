"""Predict two-second corridor entry on simulated 2-D occupancy rasters."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn

H, W = 12, 16


def frames(n, seed):
    """One moving object. Each pixel is 1 m, frames spaced by one second."""
    rng = torch.Generator().manual_seed(seed)
    y = torch.randint(1, H - 1, (n,), generator=rng)
    x = torch.randint(2, W - 2, (n,), generator=rng)
    dx = torch.randint(-2, 3, (n,), generator=rng)
    dy = torch.randint(-1, 2, (n,), generator=rng)
    pixels = torch.zeros(n, 2, H, W)
    row = torch.arange(n)
    pixels[row, 0, y - dy, x - dx] = 1
    pixels[row, 1, y, x] = 1
    # Target is within the center four columns and still in the frame at t+2.
    target = (
        (x + 2 * dx >= 6) & (x + 2 * dx <= 9) & (y + 2 * dy >= 0) & (y + 2 * dy < H)
    ).long()
    decoded = pixels.flatten(2).argmax(-1)
    u = 3 * (decoded[:, 1] % W) - 2 * (decoded[:, 0] % W)
    v = 3 * (decoded[:, 1] // W) - 2 * (decoded[:, 0] // W)
    ok = (pixels.sum((2, 3)) == 1).all(-1) & (
        target == ((u >= 6) & (u <= 9) & (v >= 0) & (v < H)).long()
    )
    if not ok.all():
        raise ValueError("NO: inconsistent motion in simulator")
    return pixels, target


class Raster(nn.Module):
    def __init__(self, global_edges):
        super().__init__()
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"
        )
        self.register_buffer("grid", torch.stack((xx, yy)))
        self.encode = nn.Sequential(
            nn.Conv2d(4, 32, 1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU()
        )
        self.cross = (
            nn.MultiheadAttention(32, 4, batch_first=True) if global_edges else None
        )
        self.decode = nn.Sequential(nn.Linear(32, 48), nn.GELU(), nn.Linear(48, 2))

    def forward(self, pixels):
        grid = self.grid[None].expand(len(pixels), -1, -1, -1)
        tokens = self.encode(torch.cat((pixels, grid), 1)).flatten(2).transpose(1, 2)
        # Read from the detected current position. Local branch sees only a 3x3 neighborhood.
        point = pixels[:, 1].flatten(1).argmax(1)
        state = tokens[torch.arange(len(tokens), device=pixels.device), point]
        if self.cross is not None:
            state = (
                state
                + self.cross(state[:, None], tokens, tokens, need_weights=False)[0][
                    :, 0
                ]
            )
        return self.decode(state)


def split_frames():
    # Group by both simulated positions. Never evaluate a trajectory seen in training.
    x, y = frames(50000, 740)
    key = x[:, 0].flatten(1).argmax(1) * H * W + x[:, 1].flatten(1).argmax(1)
    unique, inv = torch.unique(key, return_inverse=True)
    order = torch.randperm(len(unique), generator=torch.Generator().manual_seed(74))
    indices = torch.zeros_like(unique).scatter_(0, inv, torch.arange(len(inv)))
    keep = indices[order]
    pivot = int(0.8 * len(keep))
    return (x[keep[:pivot]], y[keep[:pivot]]), (x[keep[pivot:]], y[keep[pivot:]])


def fit(out, epochs=45):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(77)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (x, y), (tx, ty) = split_frames()
    x, y, tx, ty = [v.to(device) for v in (x, y, tx, ty)]
    noisy = (tx + 0.08 * torch.randn_like(tx)).clamp(0, 1)
    shifted = tx.clone()
    shifted[:, 0] = tx[:, 0].roll(1, -1)
    missing = tx.clone()
    missing[:, 0] = 0
    tampered = tx.flip(1)
    report = {
        "provenance": "SIMULATED",
        "target": "in corridor at +2 seconds",
        "device": device,
        "train": len(y),
        "test": len(ty),
        "screen": "YES",
        "prior_accuracy": float((ty == 0).float().mean()),
    }
    state = {}
    for key in ("local", "nonlocal"):
        model = Raster(key == "nonlocal").to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(epochs):
            for ix in torch.randperm(len(x), device=device).split(192):
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(x[ix]), y[ix])
                loss.backward()
                opt.step()
        model.eval()
        state[key] = model.cpu().state_dict()
        model.to(device)
        with torch.no_grad():
            report[key] = {}
            for name, t in {
                "baseline": tx,
                "noise": noisy,
                "drift": shifted,
                "missing": missing,
                "reversed": tampered,
            }.items():
                p = model(t).argmax(-1)
                report[key][name] = {
                    "accuracy": float((p == ty).float().mean()),
                    "recall": float(p[ty == 1].float().mean()),
                    "specificity": float((p[ty == 0] == 0).float().mean()),
                }
    # Balanced pairs share the same observed frames. A future hidden bit changes the outcome.
    # This toy branch is never fed to either network.
    report["hidden_fork"] = {
        "scenario_id": "fork-2s-v1",
        "pairs": len(ty),
        "observable": "unobserved fair binary future branch",
        "ordinary_bound": 0.5,
        "assumed_accuracy": 1.0,
        "provenance": "ASSUMED-IMPOSSIBLE",
        "axiom": "retrocausal_query",
        "measured_evidence": None,
    }
    out.mkdir(parents=True, exist_ok=True)
    torch.save(state, out / "vision.pt")
    report["sha256"] = hashlib.sha256((out / "vision.pt").read_bytes()).hexdigest()
    (out / "vision.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    fit(Path(sys.argv[1]))


def load(path):
    """CPU inference for the two observed 12x16 raster frames."""
    report = json.loads((path / "vision.json").read_text())
    file = path / "vision.pt"
    if hashlib.sha256(file.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("Vision checkpoint SHA256 mismatch")
    state = torch.load(file, weights_only=True, map_location="cpu")
    models = {k: Raster(k == "nonlocal") for k in ("local", "nonlocal")}
    for k, model in models.items():
        model.load_state_dict(state[k])
        model.eval()

    @torch.no_grad()
    def estimate(frames):
        if (
            frames.shape != (2, H, W)
            or not ((frames == 0) | (frames == 1)).all()
            or (frames.sum((1, 2)) != 1).any()
        ):
            raise ValueError("Expected a single occupied cell in each frame")
        coords = frames.flatten(1).argmax(1)
        if (
            abs(int(coords[1] // W - coords[0] // W)) > 1
            or abs(int(coords[1] % W - coords[0] % W)) > 2
        ):
            raise ValueError("Outside simulated motion limits")
        return {
            key: float(model(frames[None].float()).softmax(1)[0, 1])
            for key, model in models.items()
        }

    return estimate
