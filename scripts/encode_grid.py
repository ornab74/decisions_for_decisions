"""Compute training activations once per training run. Never used by the app."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import grid_llama
import grid_spec as spec
import grid_training
import road
from scan_llama import select_device
from weights import FILES, verify_file


@torch.inference_mode()
def encode_grids(base, items, batch_size, progress):
    """Stream each block once across microbatches on modest training machines."""
    ordered = sorted(
        range(len(items)),
        key=lambda i: len(grid_llama.encode(spec.prefix(items[i]), base.vocab)),
    )
    groups = []
    for start in range(0, len(items), batch_size):
        indices = ordered[start : start + batch_size]
        batch = grid_llama.GridBatch(base, [items[i] for i in indices], False)
        groups.append((indices, batch))
    n = sum(batch.x.shape[0] * batch.x.shape[1] for _, batch in groups)
    progress(0, n)
    out = np.empty((len(items), spec.SITES, 4096), np.float32)
    for layer in range(32):
        base.check_file()
        block = (
            base.blocks[str(layer)]
            if base.resident or layer == 31
            else base.block(layer)
        )
        for indices, batch in groups:
            x = batch.x if layer < 31 else batch.x.float()
            attended = batch.attention(block, x)
            if layer < 31:
                batch.x = block.finish(x, attended)
            else:
                last = base.readout(x[:, batch.offset :], attended[:, batch.offset :])
                out[indices] = torch.nn.functional.normalize(last, dim=-1).cpu().numpy()
        del block
        if not base.resident:
            base.release_pages()
        progress(layer + 1, n)
    base.check_file()
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite training features")
    return out


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument(
        "--dataset",
        type=Path,
        help="Reuse the published training.json.gz instead of regenerating the queue labels",
    )
    args = p.parse_args()
    if args.batch < 1:
        p.error("Batch size must be positive")
    encoder = road.file_hash(ROOT / "grid_llama.py")
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    rows = (
        grid_training.read_dataset(args.dataset)
        if args.dataset
        else grid_training.dataset()
    )
    if spec.digest(rows) != grid_training.MANIFEST:
        raise ValueError(
            "Dataset differs from the published split. Check dependencies or use --dataset spatial/training.json.gz."
        )
    for split in grid_training.COUNTS:
        a = np.array([r["counts"] for r in rows if r["split"] == split])
        print(
            split,
            a.shape,
            "dominant bands",
            np.bincount(a.argmax(-1).ravel()),
            "centre",
            np.bincount(a[:, 40].argmax(-1)),
        )
    print("manifest", spec.digest(rows), flush=True)
    (args.out / "manifest.json").write_text(json.dumps(rows, allow_nan=False))
    for key in ("h200/model.pt", "h200/report.json"):
        verify_file(key, ROOT / key)
    model = road.Review(args.base, device=select_device(args.device))
    model.restore(
        torch.load(ROOT / "h200/model.pt", map_location="cpu", weights_only=True)
    )
    model.eval()

    def progress(layer, n):
        print(
            f"{time.perf_counter() - start:.1f}s  {layer}/32  {n} padded tokens",
            flush=True,
        )

    f = encode_grids(model.base, [r["grid"] for r in rows], args.batch, progress)
    np.save(args.out / "features.npy", f, allow_pickle=False)
    info = {
        "dataset_sha256": spec.digest(rows),
        "base_sha256": FILES["llama.bin"][1],
        "h200_sha256": FILES["h200/model.pt"][1],
        "encoder_sha256": encoder,
        "features_sha256": road.file_hash(args.out / "features.npy"),
        "torch": str(torch.__version__),
        "dtype": str(model.base.dtype),
        "device": model.device,
        "batch": args.batch,
        "seconds": round(time.perf_counter() - start, 2),
    }
    (args.out / "encoding.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    run()
