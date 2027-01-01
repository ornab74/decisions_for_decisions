#!/usr/bin/env bash
# Run on a single CUDA host with the Python requirements installed.
set -euo pipefail
cd "$(dirname "$0")"
out="${1:-runs/h200-$(date -u +%Y%m%dT%H%M%SZ)}"
base="${LLAMA_PATH:-llama.bin}"
if [[ -e "$out" ]]; then
    echo "Output directory already exists" >&2
    exit 1
fi
python - <<'PY'
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("Expected BF16-capable CUDA hardware")
print(torch.__version__,torch.cuda.get_device_name(0))
PY
python road.py fetch "$base"
python simulate.py
python -u road.py train "$out" --base "$base" --batch 128 --epochs 16
python -u vision.py "$out"
python road.py predict "$out" --base "$base" <scenes.txt >"$out/predictions.txt"
python verify.py "$out"
