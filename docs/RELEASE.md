## Local Llama 2 7B for every scan

Road review 2.0 runs the original 7B Q8_0 backbone and the H200-trained decision checkpoint on your own CPU or compatible NVIDIA GPU. The GUI, terminal, scene CLI and loopback scanner all use the same model. Every valid scan generates new activations. Missing or invalid files stop inference.

| Platform | Download |
|---|---|
| Windows x64 | `Windows-x64-setup.exe` or `Windows-x64-portable.zip` |
| Linux x64 | `Linux-x64.tar.gz` with optional `install.sh` |
| Linux ARM64 | `Linux-arm64.tar.gz` with optional `install.sh` |

Verify your archive against **SHA256SUMS.txt**. Keep the extracted folder together. Open **Models**, read the Llama license and use policy, select a processor and choose **Install and activate**. Alternatively run `RoadReview.exe setup --device cpu` or `./RoadReview setup --device cpu`. Use `--device cuda` for the NVIDIA engine.

The models occupy **7,236,196,898 bytes** plus the runtime and application. Allow 12 GB free for CPU installation or 26 GB for CUDA. Installation needs internet access. After setup, ordinary scans can run offline. The desktop shows layer progress, processor, token count and an execution ID. The terminal supports `/models`, `/device`, `/download` and `/verify`.

The checkpoint updates a full final attention projection, four experts and their selector. It retains the remaining Llama base weights. The original weights are unchanged. A CPU can take several minutes per destination. CPU runs are tested on the release platforms. This release does not include an on-device CUDA benchmark.

**Research only.** Destination bands summarize hypothetical scenes. The prior field evaluation missed every High pavement band at 162 eligible sites. Do not make road safety, routing or vehicle-control decisions from these scores.

[Installation and scanner guide](https://github.com/ornab74/decisions_for_decisions/blob/v2.0.0/LOCAL_SETUP.md) · [Memory and disk](https://github.com/ornab74/decisions_for_decisions/blob/v2.0.0/REQUIREMENTS.md) · [Model license](https://github.com/ornab74/decisions_for_decisions/blob/v2.0.0/h200/LICENSE) · [H200 archive](https://github.com/ornab74/decisions_for_decisions/releases/tag/h200-backup-v1)
