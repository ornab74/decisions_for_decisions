# Road review · Seattle release

Run the destination simulator on a Windows or Linux machine with no GPU, Python installation, cloud account or initial download of Llama 2. The release includes the desktop, the terminal interface, a signed loopback server, a weight manager and the trained portable weights.

**Research use only.** A single winter field check found only 12 matches among 411 pavement bands. The destination-only simulator missed every High band. Use the app to explore model behavior. Never use it for driving decisions.

## Choose an archive

| System | Download | Launch |
|---|---|---|
| Windows x64 | `Windows-x64-setup.exe` or `Windows-x64-portable.zip` | Road review in Start, or `RoadReview.exe` |
| Linux x64 | `Linux-x64.tar.gz` | Extract and use `./RoadReview` or `./install.sh` |
| Linux ARM64 | `Linux-arm64.tar.gz` | Extract and use `./RoadReview` or `./install.sh` |

Verify the selected file against `SHA256SUMS.txt` before opening it. The community packages are unsigned. Keep `_internal` beside the portable executable. Try `RoadReview replay` to reproduce the fixed Seattle case, `RoadReview tui` for the terminal or `RoadReview self-test` to check bundled weights.

The published Linux x64 build peaked at 78.2 MiB RAM on Debian in 18 Seattle simulations. Allow 132 MiB on disk after extraction and 400 MiB of available space during installation. First scans took a median 140 ms and repeat scans took 37 ms. See [system requirements](https://github.com/ornab74/decisions_for_decisions/blob/main/REQUIREMENTS.md) for memory, CPU and storage. Each Linux archive has a separate JSON benchmark from its build runner. Run `./RoadReview gui-benchmark` in a graphical Linux terminal to repeat the offline workload.

The desktop uses the H200's exact 28 saved conditional scores for destination mode. It computes the traffic ensemble and lattice locally. The five-field and vision paths run trained CPU networks. The full Llama GPU pipeline remains available from source and uses a separate 7.16 GB base.

[Setup and downloads](https://github.com/ornab74/decisions_for_decisions/blob/v1.0.0/LOCAL_SETUP.md) · [Research report](https://github.com/ornab74/decisions_for_decisions/blob/v1.0.0/README.md#paper) · [H200 project and base archive](https://github.com/ornab74/decisions_for_decisions/releases/tag/h200-backup-v1)

`RoadReview-source.zip` includes the project weights, training scripts, reports, evaluation and deployment code. `weights.py` verifies or downloads individual bundles. `SHA256SUMS` covers those bundles. `SHA256SUMS.base` covers the original Llama binary. The Llama 2 license, use policy and notice apply to the Llama materials. GeoNames attribution is included with the city index.
