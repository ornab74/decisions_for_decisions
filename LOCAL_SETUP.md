# Run Road review 2.0 locally

This guide covers Windows x64, Linux x64 and Linux ARM64. The desktop, terminal, one-shot commands and signed local service all run **Llama 2 7B Chat Q8_0 plus the trained decision checkpoint**. The CPU and NVIDIA CUDA paths share the same weight files. Every accepted request runs the network again.

> [!WARNING]
> A destination produces a simulated band. Actual road conditions, route and current position remain unknown. In a prospective winter test the destination model missed all 162 High pavement bands. Do not use this system to decide whether a road is safe, control a vehicle or dispatch an emergency response.

[Download v2.0.0](https://github.com/ornab74/decisions_for_decisions/releases/tag/v2.0.0) · [Hardware, disk and measurements](REQUIREMENTS.md) · [Model license](h200/LICENSE) · [Acceptable use](h200/USE_POLICY.md) · [Research](README.md#paper)

## 1. Pick a package

The Windows installer and Linux install script are per-user. The archives can also run in place. Use the complete application folder. Moving just the executable leaves its dependencies behind.

| Machine | File in the release |
|---|---|
| Windows x64 | `RoadReview-2.0.0-Windows-x64-setup.exe` or `RoadReview-2.0.0-Windows-x64-portable.zip` |
| Linux x86-64 | `RoadReview-2.0.0-Linux-x64.tar.gz` |
| Linux aarch64 | `RoadReview-2.0.0-Linux-arm64.tar.gz` |

Download the matching native package and `SHA256SUMS.txt`. Verify them before installation. A checksum establishes that the bytes match the published manifest. Review the release source and publisher separately. The executables are community builds.

### Windows PowerShell

Open PowerShell in Downloads. Change the first line to the ZIP name if using the portable package.

```powershell
$Name = 'RoadReview-2.0.0-Windows-x64-setup.exe'
$Line = Get-Content .\SHA256SUMS.txt | Where-Object { $_.EndsWith("  $Name") }
if (@($Line).Count -ne 1 -or (Get-FileHash -Algorithm SHA256 -LiteralPath $Name).Hash -ne $Line.Substring(0, 64)) { throw 'Stop. Checksum mismatch.' }
Start-Process -FilePath ".\$Name" -Wait
```

For the ZIP, replace the last line with `Expand-Archive -LiteralPath $Name -DestinationPath .\RoadReview2` and open `.\RoadReview2\RoadReview\RoadReview.exe`. An installed copy appears in Start as **Road review** and **Road review terminal**. The default installed command lives under `$env:LOCALAPPDATA\Programs\Road review`. Install the Microsoft Visual C++ 2015–2022 x64 Redistributable if PyTorch reports missing runtime DLLs.

### Linux shell

Use `arm64` instead of `x64` for a compatible ARM host. A graphical desktop is needed only for the GUI.

```bash
name=RoadReview-2.0.0-Linux-x64.tar.gz
grep -F "  $name" SHA256SUMS.txt | sha256sum --check -
# Continue only after OK.
tar -xzf "$name"
cd RoadReview
./install.sh
./RoadReview gui
```

`./install.sh` is optional. It checks `MANIFEST.sha256`, runs the package check, copies the application to a versioned subdirectory of the current user's data folder, and creates desktop and terminal launchers. The installed command is `~/.local/bin/road-review`. No root privileges are needed. The terminal uses `./RoadReview tui` in the extracted directory. Older Linux installations may need a newer glibc or the standard Tk/X11 runtime libraries. An executable mount is required for both the app and its runtime.

## 2. Install the actual model

Read the Llama 2 [license](h200/LICENSE), [notice](h200/Notice) and [acceptable use policy](h200/USE_POLICY.md). The Models tab displays these locally.

1. Open **Models**. A first launch with missing files opens this tab automatically.
2. Choose **CPU**, **NVIDIA GPU** or **Auto**. For the first installation, Auto checks for an NVIDIA driver using `nvidia-smi`. It prefers an already installed engine. An explicit CUDA choice fails if PyTorch cannot use the GPU.
3. Choose a weight folder on a drive with enough space. The default is appropriate for most installations. Select the parent of `llama.bin` and `h200` when reusing verified files.
4. Choose **Install and activate**. This installs the private Python runtime and hash-pinned PyTorch dependencies, downloads missing files and loads the model. It remembers the successful selection. If all files and the engine are already installed, choose **Verify and use existing installation** to stay offline.
5. Wait for **Verified**. The first startup reads the entire base for SHA-256. Subsequent scans in the same session reuse read-only weights and the tokenizer. Every scan computes new activations.

The desktop and terminal share one configuration. For a CPU installation, budget 12 GB of free disk during setup. For NVIDIA CUDA, budget 26 GB. The weight folder itself holds 7,236,196,898 bytes. A separate application data directory holds the runtime. Moving weights to another drive leaves the runtime on the original drive.

### Terminal setup

The terminal offers the same model management without a desktop. The examples assume the extracted application directory. In PowerShell substitute `.\RoadReview.exe` for `./RoadReview`.

```bash
./RoadReview setup --device cpu
./RoadReview verify
./RoadReview self-test
./RoadReview tui
```

To install a CUDA engine explicitly, run `./RoadReview setup --device cuda`. You can keep both runtimes. They reuse the same base, learned parameters and calibration report. CUDA uses the pinned PyTorch CUDA 12.8 distribution, an NVIDIA driver and a device supported by those wheels. This release has CPU execution evidence. GPU support still requires validation on your particular hardware.

Inside the TUI, use `/models` for the current installation, `/folder D:\Models\RoadReview` or `/folder /mnt/models/road-review` to change the folder, `/device cpu`, `/device cuda` or `/device auto` to choose an engine, and `/download` to install it. Use `/verify` to verify and reload offline. The first setup can take several minutes. Let the process finish.

### Where files go

| Item | Default location |
|---|---|
| Linux data directory | `$XDG_DATA_HOME/road-review` or `~/.local/share/road-review` |
| Windows data directory | `%LOCALAPPDATA%\RoadReview` |
| Weights | `models` below the data directory |
| Private Python and engines | `python` and `engines` below the data directory |
| Active folder and processor | `local.json` in the data directory |

Use `--models PATH` or `--device cpu` on a single command to override stored values. `ROAD_MODELS` supplies a weight folder, while `ROAD_REVIEW_HOME` relocates the entire data directory. Set the latter before setup and reuse it at launch. Local environments use absolute interpreter paths. To move the runtime, install it again at the new location. The model folder may be copied intact. Use a local filesystem that supports large files and hard links on Linux.

## 3. Run scans and inspect evidence

```bash
./RoadReview destination "Seattle, WA" --json
./RoadReview destination "47.6062, -122.3321"
./RoadReview scene _internal/scenes.txt
./RoadReview tui --plain
```

The desktop accepts a destination alone. Enter a city and region or decimal coordinates. Check the resolved city and clock. City matching represents an approximate centre. A street prefix may be discarded. Coordinates use an approximate solar clock. The default mode is local simulation. The optional weather refresh downloads a global NOAA airport snapshot. It does not transmit the destination, observe the road or measure a route.

For individual scenes, choose **Scene lab** or `/scene`. An example is `urban | rain | moderate | none | wet road`. `/scanner` switches between the NAZA and Roadscanner input envelopes. `/grid` displays the last simulation, `/history` lists this session's destinations and `/quit` exits. Reading session history is a display operation. Enter the destination again for a new forward pass.

**Self-test** processes four sample scenes as one real batch. The expected choices are Low, Medium, High and a withheld label. The separate `package-test` command checks installation assets only. An incomplete or invalid observation may cause a refusal before scoring. No stored result is substituted.

The JSON output includes `backend.kind` equal to `llama`, `backend.device`, `base_sha256` and `sha256` inside `backend`, plus an `inference` object. Inspect `scan_id`, `device`, `layers`, `prompts`, `input_tokens`, `prefix_nodes`, `storage` and `elapsed_ms`. Each destination uses 28 scenario prompts plus 25 distinct field probes. A unique ID records an execution. It cannot attest to the calculation by itself. For independent checks inspect the worker process, layer events and release tests.

The model receives the five simulated fields for each scenario. Place and time change the scenario weights in the spatial ensemble. Neither a location name nor a saved city decision is passed to Llama. Repeated inputs can legitimately yield identical scores. An ordinary Seattle query uses the current time, so Low is never forced. The **Surface lattice** tab is a separate, small two-frame motion experiment. Its scores never stand in for the road classifier.

## 4. Download, verify or transfer weights separately

The standalone release asset `weights.py` needs Python 3.11 or newer and the standard library. The native executable exposes the same commands through `weights`. The `inference` bundle is the only model bundle needed for local decision scans.

```bash
python weights.py inference --dest models
python weights.py inference --dest models --check
./RoadReview setup --device cpu --models models
./RoadReview verify --models models
```

The weight-only command does not install a Python engine. On a machine with the engine already installed, `verify` is sufficient. For an offline host, complete one setup while connected, then keep the data directory and model path in place. An air-gapped deployment can use a separately prepared native Python environment with the matching wheels and a verified copy of the three files below.

| File | Bytes | SHA-256 |
|---|---:|---|
| `llama.bin` | 7,160,799,872 | `3bfdde943555c78294626a6ccd40184162d066d39774bd2c98dae24943d32cc3` |
| `h200/model.pt` | 75,367,623 | `814bcef3e5cd26a6b3ced7c123f53dec4255ef120fd3c6d262eaefb423b7ced7` |
| `h200/report.json` | 29,403 | `63c7f9ce1135e6ccc52d900d5c4cd9db187f0534fbb7e9856eb9545c1da9bef5` |

The downloader obtains the [specified GGJT v3 Q8_0 base](https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML/resolve/main/llama-2-7b-chat.ggmlv3.q8_0.bin) and project files from a pinned GitHub revision. A partially transferred file ends in `.part`. Restart the same command to resume when the host supports ranges. The final name is created only after size and SHA-256 validation. If a completed file is corrupt, move it aside and rerun setup. Existing final files are never silently replaced. The [verified GitHub backup](backup/README.md) includes an independent copy of the exact base in eight parts and the H200 project archive.

Additional bundles support research. `base` and `decision` fetch the corresponding pieces separately. `vision`, `destination` and `data` retrieve the other experiments. `cpu` and `portable` refer to the **historical v1 models and results**. They cannot satisfy a v2 scan. `release` excludes the 7B base and `all` includes all research files. See [project SHA-256](SHA256SUMS) and [base SHA-256](SHA256SUMS.base).

## 5. Source installation

Use Python 3.12 with Tk for the GUI. Linux distributions often provide `python3-tk` separately. Git must support the repository's SHA-256 object format. The source ZIP in the release is an alternative to a clone.

```bash
git clone https://github.com/ornab74/decisions_for_decisions.git
cd decisions_for_decisions
git switch --detach v2.0.0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-client.txt waitress==3.0.2 uv==0.13.9
python app.py setup --device cpu
python app.py gui
python app.py tui
```

For Windows use `py -3.12 -m venv .venv` and `.\.venv\Scripts\python.exe` in place of `python`. Activate the environment to put `uv` on PATH. Source users with PyTorch already installed run that interpreter directly. To use a compatible NVIDIA build in an existing Python environment, install the appropriate [official PyTorch distribution](https://pytorch.org/get-started/locally/) in that environment and confirm `python -c "import torch; print(torch.cuda.is_available())"` prints `True`. Keep the PyTorch installation in a dedicated environment to avoid changing unrelated projects.

To build native launchers use a clean environment with `python -m pip install -r requirements-build.txt`, then run `python scripts/build_desktop.py` and `python scripts/package_release.py`. Build on the target operating system. The GitHub workflow also builds the per-user Windows installer with Inno Setup. Run `python -m unittest -q` in an environment with `requirements-live.txt` installed for the full suite.

## 6. Connect NAZA and Roadscanner on the same computer

The packaged GUI and TUI run directly against the local worker. The optional signed scanner lets the upstream programs use one additional long-lived instance. If memory is limited, close the GUI before starting the scanner. The service binds to `127.0.0.1`. It needs neither a DigitalOcean token nor an external server.

Create the private key once. Keep it outside every source and model directory. An existing key can be reused. Start the service in one terminal and leave it running during the test.

```bash
./RoadReview init
./RoadReview serve --device cpu --destination-mode simulation
```

For NVIDIA, choose `--device cuda`. The service loads and verifies the weights before announcing readiness. `--destination-mode simulation` enables an explicitly simulated response for a signed destination-only request with absent or unknown observations. Partially completed observations keep the usual input policy.

The two patches target the exact upstream revisions below. Use fresh sibling checkouts to avoid overwriting any existing work. These commands run in the decision repository, in a second terminal with the source Python environment active.

```bash
python -m pip install -r requirements-live.txt
git clone https://github.com/ornab74/NAZA.git ../NAZA
git -C ../NAZA checkout 65914e1a5f950f8a6b43811bfd54c792ce8c4cd1
git -C ../NAZA apply --check "$PWD/integrations/naza-live.patch"
git -C ../NAZA apply "$PWD/integrations/naza-live.patch"
git clone https://github.com/ornab74/roadscanner.git ../roadscanner
git -C ../roadscanner checkout 5a56c1748801ff83032a2de86e46fae31469d80d
git -C ../roadscanner apply --check "$PWD/integrations/roadscanner-local.patch"
git -C ../roadscanner apply "$PWD/integrations/roadscanner-local.patch"
export PYTHONPATH="$PWD"
export ROAD_EXPECT=llama
python ../NAZA/main.py --road-review
python check_integrations.py --expect llama --destination
```

The NAZA adapter accepts a single destination with `--road-review`. It resolves the city locally and requests one fresh signed batch of 28 generic scenarios at `/v1/scenarios`. The client and service verify the same template digest. The destination stays on the client for this request. `--road-review-fields` uses the five observations. Set `ROAD_REVIEW_LIVE=1` to use this path in NAZA's existing scanner menu.

The Roadscanner patch allows up to 1,800 seconds for the local model to finish on a slower CPU. The upstream 135-second deadline can expire on a full destination batch. The patch leaves its signature checks intact. Select the upstream `llama_local` client and configure only the private, local process. These examples set the URL and load the key from disk without displaying it.

```bash
export QRS_LLAMA_API_URL=http://127.0.0.1:8765
export QRS_LLAMA_API_TOKEN="$(cat "$HOME/.config/road-review/qrs.key")"
```

```powershell
$env:QRS_LLAMA_API_URL = 'http://127.0.0.1:8765'
$env:QRS_LLAMA_API_TOKEN = (Get-Content -Raw "$HOME\.config\road-review\qrs.key").Trim()
```

The integration harness invokes the patched NAZA command and the four pinned Roadscanner service client functions. It does not start Roadscanner's web application, accounts or databases. It checks the three sample bands, abstention and the optional destination route. Many complete model passes run sequentially. Allow substantial CPU time. A signed HTTP 422 and no label are expected for the incomplete example. Signed replies protect the service exchange. They do not establish real-world accuracy.

## 7. Troubleshooting

| Symptom | Action |
|---|---|
| Interface opens to Models | Choose Install and activate, or verify a folder containing `llama.bin` and `h200`. |
| Engine missing, weights already present | Run `setup` once on that device. A weights-only download omits the runtime. |
| CUDA requested but unavailable | Verify `nvidia-smi`, a compatible 64-bit NVIDIA driver and the installed CUDA engine. For CPU, explicitly choose `/device cpu` and `/download`. |
| CUDA runs out of memory | Close other GPU workloads or select CPU. Smaller GPUs stream the layers. No GPU memory minimum has been measured here. |
| CPU scan takes minutes | Watch the layer counter. Avoid concurrent instances. On Linux set `ROAD_THREADS=4` before launch to try four CPU threads. In PowerShell use `$env:ROAD_THREADS = '4'`. |
| Existing file has a size or hash error | Stop scanning. Move only the failed file aside. Reinstall from the same selected folder. |
| Download was interrupted | Run setup again in the same folder. A valid partial can resume. Check disk space and network access. |
| No model after an upgrade | Keep the model and runtime directories. Reopen Models and verify the existing installation. A new dependency lock can require setup for the engine. |
| Window cannot open | Confirm a graphical session and display libraries, or run the terminal command. |
| Service calls fail | Check the loopback port, identical private key, local clock, `ROAD_EXPECT=llama` and the two upstream revisions. Avoid pointing a v2 client at the v1 scanner. |

To uninstall, close the UI and service first. Use Windows Apps or remove the installed Linux version directory, its `~/.local/bin/road-review` link and the two `road-review-*.desktop` entries you installed. Weights and per-user runtimes are separate. Keep them for the next installation or remove only the directories you deliberately selected. Never remove an unrelated shared weight library.
