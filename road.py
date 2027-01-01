"""Local road review classifier. All outputs require human review."""

import argparse
import hashlib
import itertools
import json
import random
import re
import sys
import zlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import llama
from selector import Selector, action, circuit

LABELS = ["Low", "Medium", "High"]
LIMITS = {
    "location": 256,
    "road_type": 96,
    "weather": 96,
    "traffic": 96,
    "obstacles": 512,
    "sensor_notes": 1000,
    "vehicle_type": 64,
    "destination": 256,
    "quantum_results": 2048,
}
FEATURES = (
    "road_type",
    "weather",
    "traffic",
    "obstacles",
    "sensor_notes",
    "vehicle_type",
)
torch.set_num_threads(min(4, torch.get_num_threads()))


def normalize(scene):
    if not isinstance(scene, dict) or scene.keys() - LIMITS.keys():
        raise ValueError("Expected NAZA or Roadscanner scene fields")
    for k, v in scene.items():
        if (
            not isinstance(v, str)
            or len(v) > LIMITS[k]
            or any(ord(c) < 32 and c not in "\n\t" for c in v)
        ):
            raise ValueError(f"Invalid {k}")
    data = {
        k: " ".join(scene.get(k, "").lower().split()) or "unknown" for k in FEATURES
    }
    if any(
        data[k] in ("unknown", "n/a", "unspecified", "null", "?") for k in FEATURES[1:4]
    ):
        raise ValueError("Weather, traffic and obstacles required. Review manually.")
    return data


def prompt(scene):
    return (
        "[INST] Road risk (Low, Medium, High) from observations: "
        + json.dumps(scene, ensure_ascii=False, separators=(",", ":"))
        + " [/INST] [action]classify_road_risk[/action] Risk:"
    )


def vector(scene):
    x = torch.zeros(2048)
    for field, text in scene.items():
        words = re.findall(r"\w+", text)
        for feature in [
            text,
            *words,
            *[" ".join(p) for p in itertools.pairwise(words)],
        ]:
            x[zlib.crc32((field + "=" + feature).encode()) % len(x)] = 1
    return x


def demo():
    # Illustrative policy only. Split by complete weather/traffic/obstacle tuple.
    combos = list(
        itertools.product(
            [
                "clear",
                "sunny",
                "dry",
                "rain",
                "light fog",
                "snow",
                "ice",
                "dense fog",
                "flooding",
            ],
            ["low", "light", "med", "moderate", "high", "congested"],
            [
                "none",
                "no obstacles",
                "construction",
                "debris",
                "blocked lane",
                "pedestrian in lane",
            ],
        )
    )
    random.Random(74).shuffle(combos)
    for i, (w, t, o) in enumerate(combos):
        high = w in ("ice", "dense fog", "flooding") or o in (
            "blocked lane",
            "pedestrian in lane",
        )
        medium = (
            w in ("rain", "light fog", "snow")
            or t in ("high", "congested")
            or o in ("construction", "debris")
        )
        for road in ("urban", "highway", "residential"):
            yield {
                "scene": {
                    "road_type": road,
                    "weather": w,
                    "traffic": t,
                    "obstacles": o,
                    "sensor_notes": "none",
                },
                "label": "High" if high else "Medium" if medium else "Low",
                "group": str(i),
                "split": "test" if i < 50 else "val" if i < 100 else "train",
            }


def dataset(rows):
    splits = {k: [] for k in ("train", "val", "test")}
    seen = {}
    for row in rows:
        scene = normalize(row["scene"])
        split, group = row["split"], row["group"]
        if not isinstance(group, str) or not group.strip() or split not in splits:
            raise ValueError("Invalid group or split")
        for key in (group.strip(), tuple(scene.values())):
            if seen.setdefault(key, split) != split:
                raise ValueError("Group or scene leakage between splits")
        splits[split].append((scene, LABELS.index(row["label"])))
    for name, subset in splits.items():
        if {y for _, y in subset} != {0, 1, 2}:
            raise ValueError(f"Need all three labels in {name}")
    return splits


class Decision(nn.Module):
    def __init__(self, base=None):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.base = llama.Backbone(base, self.device) if base else None
        self.head = nn.Sequential(nn.Linear(2048, 64), nn.GELU(), nn.Linear(64, 3)).to(
            self.device
        )
        if base:
            self.selector = Selector().to(self.device)
            self.semantic = nn.Sequential(
                nn.LayerNorm(4096),
                nn.Linear(4096, 128),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(128, 3),
            ).to(self.device)

    def forward(self, scenes):
        lexical = self.head(torch.stack([vector(x) for x in scenes]).to(self.device))
        if self.base is None:
            return lexical, None
        semantic = self.semantic(self.base([prompt(x) for x in scenes]))
        gate = self.selector(lexical, semantic)
        return torch.lerp(lexical, semantic, gate), (lexical, semantic, gate)

    def export(self):
        return {
            k: p.detach().cpu().clone()
            for k, p in self.named_parameters()
            if p.requires_grad
        }

    def restore(self, weights):
        expected = {k for k, p in self.named_parameters() if p.requires_grad}
        if expected != weights.keys():
            raise ValueError("Unexpected checkpoint parameters")
        self.load_state_dict(weights, strict=False)


def batches(rows, size, device):
    for i in range(0, len(rows), size):
        x, y = zip(*rows[i : i + size])
        yield x, torch.tensor(y, device=device)


@torch.no_grad()
def evaluate(model, rows, size):
    model.eval()
    cm = torch.zeros(3, 3, dtype=torch.long)
    for x, y in batches(rows, size, model.device):
        pred = model(x)[0].argmax(1)
        cm += torch.bincount(3 * y.cpu() + pred.cpu(), minlength=9).view(3, 3)
    return {
        "n": len(rows),
        "confusion": cm.tolist(),
        "accuracy": cm.trace().item() / len(rows),
        "high_recall": cm[2, 2].item() / cm[2].sum().item(),
        "macro_f1": (2 * cm.diag() / (cm.sum(0) + cm.sum(1))).mean().item(),
    }


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def train(out, data=None, base=None, epochs=None, batch=None):
    torch.manual_seed(74)
    samples, bits = circuit(74)
    rng = random.Random(samples.tobytes())
    splits = dataset(
        map(json.loads, Path(data).read_text().splitlines()) if data else demo()
    )
    model = Decision(base)
    size = batch or (8 if base else 64)
    groups = [{"params": model.head.parameters(), "lr": 0.005}]
    if base:
        groups.extend(
            [
                {"params": model.selector.parameters(), "lr": 0.002},
                {"params": model.semantic.parameters(), "lr": 0.0003},
                {"params": model.base.blocks[-1].parameters(), "lr": 0.000003},
            ]
        )
    opt = torch.optim.AdamW(groups)
    counts = torch.bincount(torch.tensor([y for _, y in splits["train"]]))
    weights = counts.float().rsqrt().to(model.device)
    best = -1
    for epoch in range(epochs or (2 if base else 16)):
        model.train()
        rng.shuffle(splits["train"])
        for x, y in batches(splits["train"], size, model.device):
            opt.zero_grad(set_to_none=True)
            logits, experts = model(x)
            loss = F.cross_entropy(logits, y, weight=weights)
            if experts is not None:
                loss = loss + 0.25 * sum(
                    F.cross_entropy(z, y, weight=weights) for z in experts[:2]
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        scores = evaluate(model, splits["val"], size)
        print(epoch + 1, scores, flush=True)
        if scores["macro_f1"] > best:
            best, state, chosen = scores["macro_f1"], model.export(), epoch + 1
    model.restore(state)
    report = {
        "source": "external" if data else "synthetic",
        "base": llama.SHA if base else None,
        "labels": LABELS,
        "epoch": chosen,
        "simulated_entropy_bits": bits,
        "val_macro_f1": best,
        "test": evaluate(model, splits["test"], size),
    }
    path = Path(out)
    path.mkdir(parents=True, exist_ok=False)
    torch.save(state, path / "model.pt")
    report["sha256"] = digest(path / "model.pt")
    (path / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    return report


def load(folder, base=None):
    folder = Path(folder)
    report = json.loads((folder / "report.json").read_text())
    if report["base"] != (llama.SHA if base else None) or report["labels"] != LABELS:
        raise ValueError("Checkpoint/base mismatch")
    path = folder / "model.pt"
    if digest(path) != report["sha256"]:
        raise ValueError("Checkpoint SHA256 mismatch")
    model = Decision(base)
    model.restore(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()

    allowed = {k: set() for k in FEATURES}
    if report["source"] == "synthetic":
        for row in demo():
            for k, v in normalize(row["scene"]).items():
                allowed[k].add(v)
        allowed["sensor_notes"].add("unknown")
        allowed["road_type"].add("unknown")

    @torch.no_grad()
    def predict(payload):
        scene = normalize(payload["scene"] if set(payload) == {"scene"} else payload)
        if report["source"] == "synthetic":
            for k, v in scene.items():
                if v not in allowed[k]:
                    raise ValueError(f"Unfamiliar {k} in demo. Review manually.")
        logits, experts = model([scene])
        scores = logits[0].softmax(0)
        route = "lexical"
        if experts is not None:
            a, b, _g = experts
            route = "blend"
            if a.argmax() != b.argmax():
                route = "review"
        if scores.max().item() < 0.6:
            route = "review"
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid scores")
        return {
            "label": None if route == "review" else LABELS[int(scores.argmax())],
            "action": action(route),
            "semantic_weight": float(experts[2].item()) if experts is not None else 0.0,
            "model": "llama-fusion" if base else "lexical",
            "source": report["source"],
            "scores": dict(zip(LABELS, scores.tolist())),
            "review_required": True,
        }

    return predict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fetch", "train", "predict", "gui"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--base")
    parser.add_argument("--data")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    if args.command == "fetch":
        llama.fetch(args.path)
        print("Verified", llama.SHA)
    elif args.command == "train":
        if (
            args.path.exists()
            or min(args.epochs or 1, args.batch or 1) < 1
            or 0 in (args.batch, args.epochs)
        ):
            parser.error("Use a fresh output directory and positive epochs/batch")
        train(args.path, args.data, args.base, args.epochs, args.batch)
    elif args.command == "gui":
        from desktop import run

        run(args.path, args.base)
    else:
        predict = load(args.path, args.base)
        for line in sys.stdin:
            try:
                print(json.dumps(predict(json.loads(line))), flush=True)
            except (ValueError, TypeError) as exc:
                print(
                    json.dumps(
                        {
                            "error": str(exc),
                            "review_required": True,
                            "action": action("review"),
                        }
                    ),
                    flush=True,
                )
