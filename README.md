# Road review

A local CustomTkinter application and command-line pipeline for reviewing simulated road scenes. The text model makes three ordered choices in one call. A separate vision experiment compares two ways of reading two occupancy frames. Both experiments use generated inputs. **No real driving performance has been established. Keep a human in the loop. Never use these outputs to authorize a route or control a vehicle.**

[Evaluation and limitations](RESULTS.md) · [Approved dataset](results/approved.zip) · [Screening votes](results/votes.md) · [Scenario manifest](results/manifest.json) · [Llama terms](h200/LICENSE)

## Start locally

Use Python 3.11 or 3.12. The desktop needs Tk. The CLI runs headless. A CPU checkpoint and the small lattice checkpoint are included.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py cpu h200
python -m unittest -v
python road.py predict cpu < scenes.txt
python road.py gui cpu
```

**Road scene** lets you select or type observations for road type, weather, traffic, obstacles and pavement. **Surface lattice** shows a separate moving-object experiment. Step through held-out trajectories and compare local and nonlocal scores against the simulated outcomes.

## Run Llama 2

Install a CUDA-enabled build of Torch on a BF16-capable GPU before installing requirements. The reference machine was a DigitalOcean NVIDIA H200. The base file is 7,160,799,872 bytes. Review [Meta’s Llama 2 license](h200/LICENSE) and [acceptable use policy](h200/USE_POLICY.md). The independently distributed [GGJT v3 Q8_0 base](https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML) is required alongside the trained checkpoint.

```sh
python road.py fetch llama.bin
python road.py predict h200 --base llama.bin < scenes.txt
python road.py gui h200 --base llama.bin
```

SHA-256 is checked before reading the base on each load. The expected digest is `3bfdde943555c78294626a6ccd40184162d066d39774bd2c98dae24943d32cc3`. Each model report pins its checkpoint digest. Obtain reports and code from a trusted commit. Checksums detect mismatched bytes and cannot establish that a dataset is trustworthy.

## Offline integration

The CLI accepts UTF-8 JSON Lines. Send [NAZA](https://github.com/ornab74/NAZA/blob/65914e1a5f950f8a6b43811bfd54c792ce8c4cd1/main.py) road observations directly or in a [Roadscanner](https://github.com/ornab74/roadscanner/blob/5a56c1748801ff83032a2de86e46fae31469d80d/services/llama_scanner/app.py) scene envelope. See [three example requests](scenes.txt). This local adapter preserves the existing applications and their signed network boundaries. It does not run a network service or send inputs to an external model.

```python
from pathlib import Path
from road import load

predict = load(Path("cpu"))
result = predict({"scene": {
    "road_type": "urban", "weather": "rain", "traffic": "moderate",
    "obstacles": "none", "sensor_notes": "wet road"
}})
print(result["action"], result["label"], result["flags"])
```

- `risk` estimates the simulated overall band. `conditions` covers surface and visibility. `conflict` covers obstacles and traffic. Each returns Low, Medium and High scores and classifier weights. These are class scores, not accident probabilities.
- `[action]road_review[/action]` is a fixed part of the model prompt. Output tags are restricted to the application's decision paths. They cannot execute commands.
- `label: null` or `[action]review[/action]` means the system withheld a label. Treat all subsidiary scores as diagnostics. Every response requests human review. Missing or malformed inputs, unverified vocabulary, incompatible factors, a score below 0.70 for any winning question, inconsistent bands or more than 20% aggregate dissent on the overall band can cause abstention.
- `sensor_notes` is the pavement field for this experiment. Location, destination, vehicle type, history preferences and quantum_results are excluded from the feature vector. Avoid identifiers in free text.
- `vision.load(Path("h200"))` returns a callable accepting a CPU tensor of shape [2, 12, 16] with a single occupied cell per frame. It estimates the center-corridor outcome under the simulator's constant-velocity assumption. This is a raster interface, not a camera detector.

## Rebuild

The training entry point runs on **one already-provisioned GPU host**. It does not create resources or require a cloud token. Set `LLAMA_PATH` to reuse a local base file. All scenarios are generated locally. The script checks or downloads the fixed base, generates votes, trains the four classifiers and selector, fits the vision networks, reloads the checkpoints and runs the verifier.

```sh
bash train_h200.sh runs/reproduction
```

For an offline CPU run use the following commands.

```sh
python screen.py
python simulate.py
python pack_data.py
python road.py train runs/lexical --epochs 12
python vision.py runs/lexical
python verify.py runs/lexical
```

The training path regenerates approved rows in memory and checks the manifest digest. Changes to exported JSONL files cannot silently add examples. New runs need separate output directories. Seeds are fixed. GPU arithmetic and library versions can affect results.

## Design

[Humoid](https://github.com/graylan0/humoid-gui) inspired the local model workflow. [NAZA JEB](https://github.com/ornab74/naza-jev-research/blob/99e4fec58c064797eec356a7d1d6d70d1b01d5a0/naza_jev/local.py), [TypeSafe Jev](https://docs.typesafe.ai/introduction.md) and [Cloudflare Clef](https://huggingface.co/Cloudflare/clef-flash) informed the structured decisions and confidence routing. The questions are fixed and road-specific. No head-to-head benchmark against those systems was performed.

1. **Lexical** hashes words and adjacent phrases. Three question vectors share evidence through self-attention. This path runs independently on CPU.
2. **Context** pools the frozen Llama activations from layers 8, 16 and 24 into a 3 × 8 lattice of depth and sequence position. A local convolution and all-to-all attention combine nearby and distant signals. Three learned queries read the lattice.
3. **Semantic** updates all 16,777,216 entries of the last attention output projection in FP32. The first 31 blocks remain frozen in BF16. Cached residuals and pre-projection activations avoid repeating the whole backbone every epoch. This is dense fine-tuning of one projection. It uses no low-rank adapters.
4. **Fields** separately encodes each of the five observation fields, subtracts a field-specific unknown reference and learns their interactions. Identical phrases share feature computation.
5. **Selection** learns a different mixture for each question using distributions, margins, entropy, disagreement and the unseen word fraction. It is fitted on a held-out partition. Temperature scaling uses a separate calibration partition, with distinct temperatures for familiar and unfamiliar wording. The objective combines negative log likelihood and cumulative ordinal error.

The NumPy circuit simulates four qubits with Ry rotations and chained CNOTs. Reproducible measurement samples seed the scenario shuffle. No quantum device or hidden sensor is involved. The physical and counterfactual experiments are separated in [the evaluation](RESULTS.md).

Source code uses the repository GPLv3 license. The Llama-derived checkpoint is distributed under the separate [Llama 2 terms](h200/LICENSE) with [attribution](h200/Notice).
