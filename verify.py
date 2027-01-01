"""Verify a downloaded release without needing CUDA or the base model."""

import argparse
import json
from pathlib import Path

import torch

import road
import vision
from simulate import LABELS, QUESTIONS, build


def check(value, why):
    if not value:
        raise ValueError(why)


def verify(folder):
    report = json.loads((folder / "report.json").read_text())
    path = folder / "model.pt"
    check(report["sha256"] == road.file_hash(path), "Wrong checkpoint digest")
    check(
        report["version"] == road.VERSION and report["source"] == "simulated",
        "Wrong model version or source",
    )
    check(
        report["labels"] == list(LABELS) and report["questions"] == list(QUESTIONS),
        "Wrong questions or choices",
    )
    check(report["manifest"]["sha256"] == road.DATA_SHA, "Wrong data fingerprint")
    state = torch.load(path, weights_only=True, map_location="cpu")
    check(
        sum(t.numel() for t in state.values()) == report["parameters"],
        "Wrong parameter count",
    )
    check(all(torch.isfinite(t).all() for t in state.values()), "Nonfinite weights")
    if report["base"]:
        check(report["base"] == road.llama.SHA, "Wrong Llama base")
        check(
            state["base.blocks.31.w.attention_wo"].shape == (4096, 4096),
            "Wrong dense projection",
        )
        for name, module in [
            ("selector", road.Selector()),
            ("heads.0", road.JointHead(road.WIDTH)),
            ("heads.1", road.Surface()),
            (
                "heads.2",
                torch.nn.Sequential(torch.nn.LayerNorm(4096), road.JointHead(4096)),
            ),
            ("heads.3", road.FieldHead()),
        ]:
            module.load_state_dict(
                {
                    key[len(name) + 1 :]: v
                    for key, v in state.items()
                    if key.startswith(name + ".")
                }
            )
    else:
        road.load(folder)
    for name in ("test", "stress", "challenge"):
        n = report["manifest"]["counts"][name]
        for expert, metrics in report["metrics"][name].items():
            if expert in ("mean_weights", "review_policy"):
                continue
            for q in QUESTIONS:
                c = torch.tensor(metrics[q]["confusion"])
                check(
                    c.shape == (3, 3) and c.sum().item() == n,
                    "Confusion matrix count mismatch",
                )
                check(
                    abs(c.trace().item() / n - metrics[q]["accuracy"]) < 0.00001,
                    "Accuracy mismatch",
                )
    if report["base"] or (folder / "vision.json").exists():
        check_vision(folder)
    print(
        f"{folder} verified, {report['parameters']:,} parameters, SHA256 {report['sha256']}"
    )


def check_vision(folder):
    # Independently replay every held-out input with the published weights.
    meta = json.loads((folder / "vision.json").read_text())
    predict = vision.load(folder)
    pixels, truth = vision.split_frames()[1]
    predictions = [predict(x) for x in pixels]
    for key in ("nonlocal", "local"):
        accuracy = sum(
            int(row[key] > 0.5) == int(y) for row, y in zip(predictions, truth)
        ) / len(truth)
        check(
            abs(accuracy - meta[key]["baseline"]["accuracy"]) < 1e-5,
            "Vision replay mismatch",
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    manifest = build()[1]
    check(manifest["sha256"] == road.DATA_SHA, "Generator fingerprint mismatch")
    for folder in args.folders:
        verify(folder)


if __name__ == "__main__":
    main()
