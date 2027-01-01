"""Paired evaluation on all 24 held-out cities, with the published head locked."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import grid_llama
import grid_model
import grid_spec as spec
import grid_training
import road
from local_runtime import settings
from scan_llama import select_device
from weights import BUNDLES, FILES, verify_file

SEED = 41106


def summarize(logits, target, ids):
    """Summarize per-city scores with equal weight for each city centre."""
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    predicted = logits.argmax(-1)
    labels = target.argmax(-1)
    matches = predicted == labels[:, None]
    losses = -(target[:, None] * logits.log_softmax(-1)).sum(-1)
    shifts = (logits[:, 0].softmax(-1) - logits[:, 1].softmax(-1)).abs().amax(-1)
    gain = (losses[:, 1] - losses[:, 0]).double().numpy()
    rng = np.random.default_rng(SEED)
    samples = rng.choice(gain, (10000, len(gain)), replace=True).mean(axis=1)
    return {
        "centres": len(ids),
        "metric": "Mean natural-log cross-entropy with the simulator distribution at site 40. Lower is better.",
        "primary_cross_entropy": losses[:, 0].mean().item(),
        "near_only_cross_entropy": losses[:, 1].mean().item(),
        "primary_dominant_matches": int(matches[:, 0].sum()),
        "near_only_dominant_matches": int(matches[:, 1].sum()),
        "changed_bands": int((predicted[:, 0] != predicted[:, 1]).sum()),
        "mean_max_abs_probability_shift": float(shifts.mean()),
        "direct_links_lower_loss_on": int((gain > 0).sum()),
        "direct_links_higher_loss_on": int((gain < 0).sum()),
        "mean_ce_gain_near_minus_primary": float(gain.mean()),
        "paired_city_resampling": {
            "caution": "Descriptive only. Cities may have overlapping catchments. No field observations.",
            "draws": len(samples),
            "seed": SEED,
            "percentiles_2_5_and_97_5": np.quantile(samples, [0.025, 0.975]).tolist(),
        },
        "rows": [
            {
                "geonames_id": key,
                "target": target[i].tolist(),
                "primary_logits": logits[i, 0].tolist(),
                "near_only_logits": logits[i, 1].tolist(),
                "ce_gain_near_minus_primary": float(gain[i]),
            }
            for i, key in enumerate(ids)
        ],
    }


@torch.inference_mode()
def evaluate(folder, device, batch_size):
    start = time.perf_counter()
    data = grid_training.read_dataset(ROOT / "spatial/training.json.gz")
    test = [r for r in data if r["split"] == "test"]
    ids = [r["geonames_id"] for r in test]
    for name in BUNDLES["spatial"]:
        verify_file(name, ROOT / name)
    report = json.loads((ROOT / "spatial/report.json").read_bytes())
    if (
        report["identities_by_split"]["test"] != ids
        or len(ids) != 24
        or report["head_sha256"] != FILES[grid_model.HEAD][1]
        or any(row["grid"]["coupling"] != spec.DEFAULT_COUPLING for row in test)
    ):
        raise ValueError("Unexpected held-out cities, head or coupling")
    for key in BUNDLES["decision"]:
        verify_file(key, folder / key)
    m = road.Review(folder / "llama.bin", device=select_device(device))
    m.restore(
        torch.load(folder / "h200/model.pt", map_location="cpu", weights_only=True)
    )
    m.eval()
    w, b = grid_model.parameters(m.device)
    target = (
        torch.tensor([r["counts"][spec.CENTER] for r in test], dtype=torch.float32)
        / grid_training.TRIALS
    )
    records = []
    for start_id in range(0, len(test), batch_size):
        grids = [r["grid"] for r in test[start_id : start_id + batch_size]]

        end_id = start_id + len(grids)

        def progress(text, done, total, start_id=start_id, end_id=end_id):
            if done == 1 or done % 4 == 0:
                print(
                    f"{time.perf_counter() - start:.1f}s  cities {start_id + 1}..{end_id}  {text}  {done}/{total}",
                    file=sys.stderr,
                    flush=True,
                )

        hidden, trace = grid_llama.features(m.base, grids, progress=progress)
        if any(x <= 0 for x in trace.far[0]) or any(trace.far[1]):
            raise RuntimeError("The graph masks were not applied as specified")
        records.append(F.linear(hidden, w, b)[:, :, spec.CENTER].cpu())
        del hidden, trace
    return {
        "purpose": "Post-fit paired link ablation. Synthetic test set. No fitting, threshold adjustment or model selection.",
        "used_for_model_selection": False,
        "input_sha256": {
            k: FILES[k][1]
            for k in (
                *BUNDLES["inference"],
                *BUNDLES["spatial"],
                "spatial/training.json.gz",
            )
        },
        "device": m.device,
        "dtype": str(m.base.dtype),
        "batch": batch_size,
        "torch": str(torch.__version__),
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "class_order": list(spec.LABELS),
        "summary": summarize(torch.cat(records), target, ids),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.batch <= 24:
        p.error("Choose a batch of 1 to 24 cities")
    result = evaluate(*settings(args.models, args.device), args.batch)
    args.out.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in result["summary"].items() if k != "rows"}, indent=2
        )
    )
