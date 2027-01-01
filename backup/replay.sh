#!/usr/bin/env bash
# Reproduce the original three commands in a separate directory. Never overwrite a saved run.
set -euo pipefail
cd "$(dirname "$0")/decision"
test ! -e replay || { echo 'Choose a fresh restore for a new replay' >&2; exit 2; }
echo '3bfdde943555c78294626a6ccd40184162d066d39774bd2c98dae24943d32cc3  llama.bin' | sha256sum -c -
python3 -u road.py train replay --base llama.bin --epochs 16 --batch 128
python3 -u vision.py replay
python3 -u road.py predict replay --base llama.bin < scenes.txt > replay/predictions.txt
