# Road scene review

Experimental human review tool for structured road observations. It estimates Low, Medium or High risk. Never use it to control a vehicle, authorize a route, or estimate accident probability. All included training examples are **synthetic**. They test a simple rule set with shared vocabulary across splits. Real-world accuracy is unknown.

## Run the desktop or CLI

Use Python 3.11 or 3.12 with Tk installed for the GUI. Install a matching CUDA-enabled Torch build first on a GPU machine.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python road.py predict demo < scenes.txt
python road.py gui demo
```

The CPU demo is a small neural network on field-specific hashed words and phrases. The GUI follows [Humoid's](https://github.com/graylan0/humoid-gui) local model pattern with a new CustomTkinter application. The CLI reads one JSON object per line. Pass [NAZA](https://github.com/ornab74/NAZA/blob/65914e1a5f950f8a6b43811bfd54c792ce8c4cd1/main.py) scanner data directly or wrap it in the [Roadscanner](https://github.com/ornab74/roadscanner/blob/5a56c1748801ff83032a2de86e46fae31469d80d/services/llama_scanner/app.py) scene envelope. This is an offline adapter. Existing HTTP services, authentication and signing remain separate.

Weather, traffic and obstacles are required. The model also uses road type, sensor notes and vehicle type. Location, destination and quantum_results are omitted from features. Remove identifiers from free text. Demo predictions are restricted to the vocabulary in `road.demo()`. A missing label or error means manual review.

## Train with Llama 2 on one H200

Review the [Llama 2 agreement](h200/LICENSE) and [use policy](h200/USE_POLICY.md). The [7B chat file](https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML) is downloaded separately. SHA-256 is checked on download and on every load.

```sh
python road.py fetch llama.bin
python road.py train runs/trial --base llama.bin --epochs 3 --batch 24
python road.py predict runs/trial --base llama.bin < scenes.txt
python road.py gui runs/trial --base llama.bin
```

The GGJT v3 reader dequantizes Q8_0 blocks, keeps the first 31 transformer blocks frozen in BF16 and updates the entire last block in FP32 with AdamW. It saves only trainable weights. A semantic classifier reads the last hidden state after a fixed `[action]classify_road_risk[/action]` prompt. A learned gate mixes its logits with the lexical classifier using class probabilities, entropy and disagreement. Each head also has an auxiliary classification loss. The model never runs generated commands. Action tags are fixed outputs. Disagreement or a maximum score below 0.60 sends the example for manual review. This threshold is experimental. Scores are uncalibrated.

A NumPy four-qubit state vector with Ry rotations and CNOTs supplies reproducible training shuffle samples. The reported entropy measures the simulated measurement distribution. It provides no physical quantum randomness or demonstrated accuracy benefit.

## Train with reviewed data

Supply UTF-8 JSONL with one record per line, for example

```json
{"scene":{"road_type":"urban","weather":"rain","traffic":"moderate","obstacles":"none","sensor_notes":"none"},"group":"route-07-day-3","split":"train","label":"Medium"}
```

Use train, val and test splits with all three labels in each. Keep related trips and near duplicates together. The loader rejects cross-split groups and identical normalized scenes. Label independently of the model and reserve unseen routes and dates for evaluation.

```sh
python road.py train runs/reviewed --base llama.bin --data data/reviewed.jsonl --epochs 3 --batch 24
```

Omitting --data runs 972 generated scenes grouped by weather, traffic and obstacle combination. Omitting --base trains only the lexical network. Each run needs a fresh output directory. Validation macro F1 selects the checkpoint. Test confusion matrices have true labels by row and predictions by column in Low, Medium, High order, before abstention. Compare high-risk recall, false negatives and abstention coverage on reviewed data before considering any operational trial. Only load trusted checkpoints and reports together.

Code uses the repository GPLv3 license. Llama-derived weights are governed by the separate Llama 2 terms in h200/.
