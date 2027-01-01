"""Export the existing CPU and vision tensors losslessly. Never train a model."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vision
from weights import verify_file


def export(folder):
    torch.set_num_threads(2)
    folder.mkdir(exist_ok=True, parents=True)
    for name in ("cpu/model.pt", "h200/vision.pt"):
        verify_file(name, ROOT / name)
    cpu = torch.load(ROOT / "cpu/model.pt", map_location="cpu", weights_only=True)
    raster = torch.load(ROOT / "h200/vision.pt", map_location="cpu", weights_only=True)
    values = {k.removeprefix("heads.0."): v.detach().numpy() for k, v in cpu.items()}
    for key, tensors in raster.items():
        for k, v in tensors.items():
            values[f"{key}/{k}"] = v.detach().numpy()
    frames, labels = vision.split_frames()[1]
    values["frames"] = frames.flatten(2).argmax(-1).numpy().astype("uint8")
    values["labels"] = labels.numpy().astype("uint8")
    path = folder / "weights.npz"
    # Deterministic, uncompressed. NumPy can open it without pickle.
    np.savez(path, **values)
    np.savez(folder / "vision.npz", **{k: v for k,v in values.items() if "/" in k or k in ("frames", "labels")})
    with np.load(path, allow_pickle=False) as check:
        for key, t in values.items():
            np.testing.assert_array_equal(check[key], t)
    print("Verified", len(values), "arrays and", len(labels), "trajectories")


if __name__ == "__main__":
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "portable")
