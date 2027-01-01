"""Local training and inference for the three road questions."""

import argparse
import hashlib
import itertools
import json
import sys
import time
import zlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import llama
from screen import CONTROL, canonical
from selector import FieldHead, JointHead, Selector, Surface, action
from simulate import (
    ALT,
    FLOW,
    GROUND,
    LABELS,
    OBJECT,
    QUESTIONS,
    ROAD,
    SKY,
    SPLITS,
    build,
    feasible,
    text_of,
)

torch.set_num_threads(min(4, torch.get_num_threads()))
EXPERTS = ("lexical", "context", "semantic", "fields")
LIMITS = {
    "location": 512,
    "road_type": 128,
    "weather": 256,
    "traffic": 256,
    "obstacles": 1024,
    "sensor_notes": 4096,
    "vehicle_type": 64,
    "destination": 256,
    "quantum_results": 2048,
}
WIDTH = 2048
VERSION = 3
DATA_SHA = "c6bde750d8fe0d301e17a1526763e2e7a41f831638fb3d7c348725344c3de51c"


def normalize(payload):
    if isinstance(payload, dict) and payload.keys() == {"scene"}:
        payload = payload["scene"]
    if not isinstance(payload, dict) or payload.keys() - LIMITS.keys() - {"store"}:
        raise ValueError("Expected a NAZA or Roadscanner scene")
    for k, v in payload.items():
        if k == "store" and type(v) is bool:
            continue
        if (
            k == "store"
            or not isinstance(v, str)
            or len(v) > LIMITS[k]
            or any(ord(c) < 32 for c in v)
        ):
            raise ValueError(f"Invalid {k}")
    scene = {
        k: " ".join(payload.get(k, "").lower().split())
        for k in ("road_type", "weather", "traffic", "obstacles", "sensor_notes")
    }
    for k in ("weather", "traffic", "obstacles"):
        if scene[k] in ("", "unknown", "unspecified", "n/a", "null", "?"):
            raise ValueError(f"Need {k} for review")
    text = text_of(scene)
    if not text.isascii() or len(text) > 380 or CONTROL.search(text):
        raise ValueError("Unsupported observation. Review manually.")
    return text


def unsupported(payload):
    """Do not accept a novel combination of words just because the tokens are familiar."""
    raw = payload.get("scene", payload)
    reasons = []
    factors = []
    for field, table, alts in zip(
        ("weather", "sensor_notes", "traffic", "obstacles", "road_type"),
        (SKY, GROUND, FLOW, OBJECT, ROAD),
        ALT,
    ):
        value = " ".join(raw.get(field, "").lower().split())
        lookup = {row[0]: i for i, row in enumerate(table)}
        lookup.update({v: i for i, v in enumerate(alts)})
        if value not in lookup:
            reasons.append("unverified " + field.replace("_", " "))
        else:
            factors.append(lookup[value])
    if not reasons and not feasible(tuple(factors)):
        reasons.append("inconsistent observations")
    return reasons


def prompt(t):
    return (
        "[INST] Rate road risk, surface and visibility, then traffic conflict. Low, Medium or High. Scene: "
        + json.dumps(t)
        + " [/INST] [action]road_review[/action]"
    )


def lexical(texts, vocab, device):
    x = torch.zeros(len(texts), WIDTH)
    novelty = []
    indices = []
    owners = []
    for i, t in enumerate(texts):
        words = canonical(t).split()
        novelty.append(sum(w not in vocab for w in words) / max(1, len(words)))
        tokens = words + [" ".join(p) for p in itertools.pairwise(words)]
        cols = [zlib.crc32(w.encode()) % WIDTH for w in tokens]
        owners.extend([i] * len(cols))
        indices.extend(cols)
    x[owners, indices] = 1
    return x.to(device), torch.tensor(novelty, device=device)


class Review(nn.Module):
    def __init__(self, base=None):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.heads = nn.ModuleList([JointHead(WIDTH)])
        self.base = llama.Backbone(base, self.device) if base else None
        if self.base is not None:
            self.heads.extend(
                [
                    Surface(),
                    nn.Sequential(nn.LayerNorm(4096), JointHead(4096)),
                    FieldHead(),
                ]
            )
            self.selector = Selector()
        self.to(self.device)

    @torch.no_grad()
    def field_features(self, texts, batch):
        # Pool each distinct observation independently. No class labels are supplied.
        fields = ("road type", "weather", "traffic flow", "obstacle", "surface")
        parts = [t.split(". ", 4) for t in texts]
        keys = [(name, "unknown") for name in fields]
        lookup = {k: i for i, k in enumerate(keys)}
        rows = []
        for row in parts:
            indices = []
            for key in zip(fields, row, strict=True):
                if key not in lookup:
                    lookup[key] = len(keys)
                    keys.append(key)
                indices.append(lookup[key])
            rows.append(indices)
        inputs = [
            llama.encode(
                f"[INST] How does this {name} affect driving? {value} [/INST] Road safety:",
                self.base.vocab,
            )
            for name, value in keys
        ]
        outputs = []
        for i in range(0, len(inputs), batch):
            residual, _, tiles = self.base.features(inputs[i : i + batch])
            middle = tiles[:, 12:16].float().mean(1)
            deeper = tiles[:, 20:24].float().mean(1)
            outputs.append(
                sum(F.normalize(t, dim=-1) for t in (middle, deeper, residual))
            )
        features = torch.cat(outputs)
        ids = torch.tensor(rows, device=self.device)
        return (features[ids] - features[:5]).bfloat16()

    @torch.no_grad()
    def features(self, texts, vocab, batch):
        x, n = lexical(texts, vocab, self.device)
        if self.base is None:
            return (x, n)

        tokens = [llama.encode(prompt(t), self.base.vocab) for t in texts]
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        cache = [torch.empty(len(texts), 4096, device=self.device) for _ in range(2)]
        cache.append(
            torch.empty(len(texts), 24, 4096, device=self.device, dtype=torch.bfloat16)
        )
        for start in range(0, len(texts), batch):
            ix = order[start : start + batch]
            values = self.base.features([tokens[i] for i in ix])
            for target, source in zip(cache, values):
                target[ix] = source
            if len(texts) > batch and start % (batch * 16) == 0:
                print("encoded", start + len(ix), "/", len(texts), flush=True)
        return (x, n, *cache, self.field_features(texts, batch))

    def forward(self, f):
        out = [self.heads[0](f[0])]
        if self.base is not None:
            out.extend(
                [
                    self.heads[1](f[4]),
                    self.heads[2](self.base.readout(f[2], f[3])),
                    self.heads[3](f[5]),
                ]
            )
        return torch.stack(out, dim=2)

    def combine(self, logits, novelty):
        if self.base is None:
            return logits[:, :, 0].softmax(-1), torch.ones_like(logits[:, :, :, 0])
        return self.selector(logits, novelty)

    def export(self):
        return {
            k: v.detach().cpu().clone()
            for k, v in self.named_parameters()
            if v.requires_grad
        }

    def restore(self, state):
        expected = {k for k, v in self.named_parameters() if v.requires_grad}
        if state.keys() != expected:
            raise ValueError("Checkpoint has incompatible parameters")
        self.load_state_dict(state, strict=False)


def objective(p, y):
    target = F.one_hot(y, 3).float()
    nll = -(target * p.clamp_min(1e-9).log()).sum(-1)
    ordinal = ((p.cumsum(-1) - target.cumsum(-1)) ** 2).mean(-1)
    return nll + 0.5 * ordinal


def report(p, y):
    # Inputs are probabilities; every result includes coverage before any rejection policy.
    preds = p.argmax(-1)
    result = {}
    for i, k in enumerate(QUESTIONS):
        c = torch.bincount(3 * y[:, i] + preds[:, i], minlength=9).view(3, 3).cpu()
        result[k] = {
            "accuracy": round(c.trace().item() / len(y), 5),
            "macro_f1": round(
                (2 * c.diag() / (c.sum(0) + c.sum(1)).clamp_min(1)).mean().item(), 5
            ),
            "high_recall": round(c[2, 2].item() / max(c[2].sum().item(), 1), 5),
            "confusion": c.tolist(),
        }
    return result


def calibrated(p, temp):
    return (p.clamp_min(1e-9).log() / temp.reshape(-1, 3, 1)).softmax(-1)


def fit_temperatures(p, y):
    grid = torch.linspace(0.5, 4, 141, device=y.device)
    losses = torch.stack(
        [objective(calibrated(p, t.expand(3)), y).mean(0) for t in grid]
    )
    return grid[losses.argmin(0)]


def summary(p, y):
    conf, pred = p[:, 0].max(-1)
    hit = pred == y[:, 0]
    ece = sum(
        ((hit.float() - conf) * ((conf > i / 10) & (conf <= (i + 1) / 10))).mean().abs()
        for i in range(10)
    )
    return {
        "n": len(y),
        "risk_ece": round(ece.item(), 6),
        "risk_brier": round(
            (p[:, 0] - F.one_hot(y[:, 0], 3)).square().sum(-1).mean().item(), 6
        ),
        **report(p, y),
    }


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def take(f, ix):
    return tuple(x[ix] for x in f)


@torch.no_grad()
def infer_batches(model, f):
    model.eval()
    return torch.cat(
        [model(take(f, slice(i, i + 256))) for i in range(0, len(f[0]), 256)]
    )


def train(out, base=None, epochs=10, batch=64):
    if out.exists() or batch < 1 or epochs < 1:
        raise ValueError("Choose a fresh directory and positive training parameters")
    started = time.monotonic()
    torch.manual_seed(74)
    splits, manifest = build()
    if manifest["sha256"] != DATA_SHA:
        raise ValueError("Scenario manifest changed")
    print("data", manifest, flush=True)
    vocab = sorted({w for text, _ in splits["train"] for w in canonical(text).split()})
    model = Review(base)
    d = model.device
    all_rows = list(itertools.chain.from_iterable(splits[k] for k in SPLITS))
    texts, labels = zip(*all_rows)
    f = model.features(texts, set(vocab), batch)
    y = torch.tensor(labels, device=d)
    by_split = {}
    start = 0
    for name in SPLITS:
        ix = slice(start, start + len(splits[name]))
        by_split[name] = (take(f, ix), y[ix])
        start = ix.stop
    x, y = by_split["train"]
    dev, dy = by_split["dev"]
    params = [{"params": model.heads.parameters(), "lr": 0.002}]
    if base:
        params.append(
            {"params": [model.base.blocks[-1].w["attention_wo"]], "lr": 0.00002}
        )
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    history = []
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(y), device=d).split(128):
            opt.zero_grad(set_to_none=True)
            p = model(take(x, ix)).softmax(-1)
            loss = objective(p, y[ix, :, None]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        dv = infer_batches(model, dev).softmax(-1)
        score = objective(dv, dy[:, :, None]).mean().item()
        history.append(round(score, 7))
        if score < best:
            state = model.export()
            best = score
            chosen = epoch + 1
        print("epoch", epoch + 1, "validation", score, flush=True)
    model.restore(state)
    if base:
        rx, ry = by_split["route"]
        logits = infer_batches(model, rx)
        router = torch.optim.AdamW(
            model.selector.parameters(), lr=0.012, weight_decay=0.04
        )
        for _ in range(160):
            router.zero_grad(set_to_none=True)
            blend, w = model.combine(logits, rx[1])
            loss = (
                objective(blend, ry).mean()
                + 0.012 * (w * (w.clamp_min(1e-8) * 4).log()).sum(-1).mean()
            )
            loss.backward()
            router.step()
    with torch.no_grad():
        cx, cy = by_split["cal"]
        raw, _ = model.combine(infer_batches(model, cx), cx[1])
        # Fit separate temperatures on known and novel calibration vocabularies.
        novel = cx[1] > 0.15
        temp = torch.stack(
            [fit_temperatures(raw[subset], cy[subset]) for subset in (~novel, novel)]
        )
        metrics = {}
        for name in ("test", "stress", "challenge"):
            tx, ty = by_split[name]
            z = infer_batches(model, tx)
            mix, w = model.combine(z, tx[1])
            scores = calibrated(mix, temp[(tx[1] > 0.15).long()])
            if not torch.isfinite(scores).all():
                raise ValueError("Nonfinite scores")
            metrics[name] = {
                k: summary(z[:, :, i].softmax(-1), ty)
                for i, k in enumerate(EXPERTS[: len(model.heads)])
            }
            metrics[name]["equal"] = summary(z.softmax(-1).mean(2), ty)
            metrics[name]["selector"] = summary(scores, ty)
            metrics[name]["mean_weights"] = w.mean(0).tolist()
            levels = scores.argmax(-1)
            disagreement = (w[:, 0] * (z[:, 0].argmax(-1) != levels[:, :1])).sum(-1)
            accept = (
                (scores.amax(-1).amin(-1) >= 0.70)
                & (disagreement <= 0.2)
                & (levels[:, 0] >= levels[:, 1:].amax(-1))
                & (tx[1] <= 0.15)
            )
            if name != "test":
                accept.fill_(False)  # reserved wording excluded by the input screen
            metrics[name]["review_policy"] = {
                "accepted": int(accept.sum()),
                "total": len(ty),
                "risk_correct": int((levels[accept, 0] == ty[accept, 0]).sum()),
                "high_to_low": int(
                    ((levels[accept, 0] == 0) & (ty[accept, 0] == 2)).sum()
                ),
            }
            print(name, metrics[name]["selector"]["risk"], flush=True)
    out.mkdir(parents=True)
    torch.save(model.export(), out / "model.pt")
    run = {
        "version": VERSION,
        "source": "simulated",
        "base": llama.SHA if base else None,
        "labels": LABELS,
        "questions": QUESTIONS,
        "manifest": manifest,
        "device": torch.cuda.get_device_name(0) if d == "cuda" else "cpu",
        "torch": str(torch.__version__),
        "seconds": round(time.monotonic() - started, 2),
        "batch": batch,
        "seed": 74,
        "epoch": chosen,
        "dev_loss": history,
        "metrics": metrics,
        "temperature": temp.tolist(),
        "vocabulary": vocab,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "sha256": file_hash(out / "model.pt"),
    }
    (out / "report.json").write_text(json.dumps(run, indent=2) + "\n")
    print("saved", run["sha256"], flush=True)
    return run


def load(folder, base=None):
    folder = Path(folder)
    run = json.loads((folder / "report.json").read_text())
    if (
        run["version"] != VERSION
        or run["base"] != (llama.SHA if base else None)
        or run["manifest"]["sha256"] != DATA_SHA
    ):
        raise ValueError("Incompatible model, base or data version")
    if (
        run["labels"] != list(LABELS)
        or run["questions"] != list(QUESTIONS)
        or run["source"] != "simulated"
    ):
        raise ValueError("Unexpected output schema")
    path = folder / "model.pt"
    if file_hash(path) != run["sha256"]:
        raise ValueError("Checkpoint SHA256 mismatch")
    model = Review(base)
    model.restore(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    temp = torch.tensor(run["temperature"], device=model.device)
    vocab = set(run["vocabulary"])

    @torch.no_grad()
    def predict(payload):
        text = normalize(payload)
        if len(text.split(". ")) != 5:
            raise ValueError(
                "Expected five distinct fields without embedded sentence separators"
            )
        f = model.features([text], vocab, 32)
        z = model(f)
        raw, w = model.combine(z, f[1])
        scores = calibrated(raw, temp[(f[1] > 0.15).long()])[0]
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid scores")
        levels = scores.argmax(-1).tolist()
        reasons = unsupported(payload)
        if f[1].item() > 0.15:
            reasons.append("unfamiliar wording")
        if scores.max(-1).values.min() < 0.70:
            reasons.append("uncertain choice")
        if levels[0] < max(levels[1:]):
            reasons.append("inconsistent factors")
        if w[0, 0][z[0, 0].argmax(-1) != levels[0]].sum().item() > 0.2:
            reasons.append("experts disagree")
        answers = {}
        for k, i, p, weights in zip(QUESTIONS, levels, scores, w[0]):
            answers[k] = {
                "choice": LABELS[i],
                "scores": dict(zip(LABELS, p.tolist())),
                "weights": dict(zip(EXPERTS, weights.tolist())),
            }
        return {
            "label": None if reasons else answers["risk"]["choice"],
            "action": action("review" if reasons else "blend" if base else "lexical"),
            "answers": answers,
            "review_required": True,
            "flags": reasons,
            "input": "IMPORTED",
            "training": "SIMULATED",
            "output": "DERIVED",
        }

    return predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fetch", "train", "predict", "gui"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--base")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.command == "fetch":
        llama.fetch(args.path)
        print("Verified", llama.SHA)
    elif args.command == "train":
        train(args.path, args.base, args.epochs, args.batch)
    elif args.command == "gui":
        from desktop import run

        run(args.path, args.base)
    else:
        predict = load(args.path, args.base)
        for line in sys.stdin:
            try:
                result = predict(json.loads(line))
            except (ValueError, TypeError) as exc:
                result = {
                    "action": action("review"),
                    "error": str(exc),
                    "label": None,
                    "review_required": True,
                }
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
