# Road review setup for Windows and Linux

The [desktop release](https://github.com/ornab74/decisions_for_decisions/releases/tag/v1.0.0) includes a graphical app, a keyboard interface, a command line, a signed scanner service, a weight manager and the models required for offline use. No account, Python installation, GPU, DigitalOcean token or base-model download is needed for the portable path.

**Research use only.** The Seattle model is frozen. The one-field interface returns a simulated band. In a prospective winter pavement check it produced Low for every eligible station, missing all 162 High bands. Never use the result to decide whether to drive, authorize a journey or control a vehicle.

### Hardware and disk budget

The published Linux x64 GUI peaked at **78.2 MiB RAM** during 18 offline Seattle scans across three launches on Debian. The 53.67 MiB archive used **132 MiB on disk** after extraction. The ARM64 job measured 76.92 MiB peak RAM and 128.84 MiB extracted. Allow 256 MiB available RAM for the app and 400 MiB free disk during installation. This leaves headroom for the archive and an installed copy. Windows, Linux ARM64 and GPU use differ. See [system requirements and measurements](REQUIREMENTS.md). Run `./RoadReview gui-benchmark` in a Linux desktop terminal to measure the bundled GUI on your machine.

## 1. Download the desktop

| Computer | File | Start |
|---|---|---|
| Windows x64 | [Setup EXE](https://github.com/ornab74/decisions_for_decisions/releases/download/v1.0.0/RoadReview-1.0.0-Windows-x64-setup.exe) | Run the per-user installer, then open Road review from Start |
| Windows x64, portable | [ZIP](https://github.com/ornab74/decisions_for_decisions/releases/download/v1.0.0/RoadReview-1.0.0-Windows-x64-portable.zip) | Extract the whole folder and open `RoadReview.exe` or `Terminal.cmd` |
| Linux x86-64 | [tar.gz](https://github.com/ornab74/decisions_for_decisions/releases/download/v1.0.0/RoadReview-1.0.0-Linux-x64.tar.gz) | Extract, open the folder and run `./RoadReview` |
| Linux ARM64 | [tar.gz](https://github.com/ornab74/decisions_for_decisions/releases/download/v1.0.0/RoadReview-1.0.0-Linux-arm64.tar.gz) | Use on a compatible 64-bit ARM Linux system |

Download [SHA256SUMS.txt](https://github.com/ornab74/decisions_for_decisions/releases/download/v1.0.0/SHA256SUMS.txt) from the same release. Compare the entire digest before opening a file. These community builds have no commercial code-signing certificate. Keep normal platform security controls enabled. Use the source build if your policies require it.

### Windows PowerShell

From the download directory, verify the selected file. Substitute the ZIP filename when using the portable build.

```powershell
$file = "RoadReview-1.0.0-Windows-x64-setup.exe"
$line = Get-Content .\SHA256SUMS.txt | Where-Object { $_.EndsWith("  $file") }
if (@($line).Count -ne 1) { throw "Missing or ambiguous release entry" }
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash
if ($hash -ne ($line -split "\s+")[0]) { throw "Digest mismatch" }
Write-Output "Verified"
```

For the installer, use the Start menu shortcuts **Road review** and **Road review terminal**. For the portable version, extract the ZIP before launching. Keep `_internal` alongside the executable. From a PowerShell window inside the extracted folder, run the following.

```powershell
.\RoadReview.exe self-test
.\RoadReview.exe replay
.\RoadReview.exe tui
.\RoadReview.exe gui
```

Windows Settings → Apps → Installed apps removes the installed version. The portable version stores all program files in its extracted folder. Keys, exported files and any airfield cache remain separate.

### Linux

Choose `x64` for `uname -m` equal to `x86_64` or `arm64` for `aarch64`. The packaged Linux targets use glibc. An older glibc, a musl distribution or a missing X11 runtime can require a source installation. A graphical display is only necessary for the desktop.

```bash
file=RoadReview-1.0.0-Linux-x64.tar.gz
awk -v f="$file" '$2 == f' SHA256SUMS.txt | sha256sum -c -
tar -xzf "$file"
cd RoadReview
./RoadReview self-test
./RoadReview replay
./RoadReview tui
./RoadReview gui
```

The optional `./install.sh` checks the internal file manifest, tests the executable and installs into an application-specific directory below `$XDG_DATA_HOME` or `~/.local/share`. It links `~/.local/bin/road-review` and creates two application menu entries. Run the installer as your normal user. The installed command is `~/.local/bin/road-review tui` if that directory is outside PATH. A second install of an identical bundle verifies its existing directory. For manual uninstallation, inspect the target of the link, remove only that installation, and remove the two `road-review-*.desktop` entries and the link you installed.

## 2. Try a single destination

Choose **Destination**, type `Seattle, WA`, `London, UK`, `Sydney, AU` or a decimal coordinate pair and press Enter. Only one entry is required. Check the matched place and clock. A city resolves to its centre. Coordinates use an approximate clock based on longitude. A street prefix can be discarded during city matching. Use coordinates for a specific point.

The desktop uses all 28 stored H200 score rows. It recomputes the lattice, traffic weights and median for this place and time. The `replay` command instead fixes the Seattle test clock for reproducibility. Its expected band is Low with approximately 60.9% Low, 20.7% Medium and 18.4% High. An ordinary Seattle run uses the current clock and may differ.

**Scene lab** accepts five fields. Use the examples first. Ambiguous and unsupported inputs can produce manual review. **Session** keeps recent scene results in memory. **Surface lattice** runs the two trained raster models on held-out examples. **Models** downloads or verifies files in a folder of your choice.

In the terminal, enter a place directly. Use `/grid` for the last lattice, `/scanner` to switch the input format, `/scene` for five fields, `/weather` to cycle sources, `/history` for session history, `/clear` to clear that history and `/quit` to finish. `tui --plain` disables decoration.

```bash
./RoadReview destination "Seattle, WA"
./RoadReview destination "47.6062, -122.3321" --json
./RoadReview destination "London, UK" --source Roadscanner
./RoadReview scene sample.json
```

An optional `--weather refresh` downloads the global NOAA aviation weather snapshot. No destination is sent to NOAA. `--weather cached` reads the last saved snapshot or a `--snapshot PATH`. At most four stations within 45 km and 90 minutes are considered. No suitable station means the simulator uses its ordinary priors and says so. Missing reports provide no evidence of clear weather. The cache defaults to `~/.cache/road-review/metars.csv.gz` and can be relocated with `ROAD_WEATHER_FILE`.

## 3. Download original weights

**The portable installation is already complete.** Extra downloads are for inspection, source deployments and GPU use. Choose **Models** in the GUI, or use the built-in `weights` command. The standalone [weights.py](weights.py) downloader uses only the Python 3.11+ standard library.

```bash
./RoadReview weights portable --dest models
./RoadReview weights release --dest models
./RoadReview weights release --dest models --check
```

On Windows substitute `.\RoadReview.exe` for `./RoadReview`. The downloader verifies existing files, writes new downloads to temporary files, checks length and SHA-256, then publishes each verified file. It refuses a conflicting file or symlink. Move a corrupted copy aside and retry. Use a normal NTFS or Linux filesystem supporting hard links. Verification works offline.

| Bundle | Contents |
|---|---|
| `portable` | NumPy export, scenario table, CPU report, queue weights, queue report and location index |
| `cpu` | Original CPU checkpoint and report |
| `vision` | Both vision networks and report |
| `decision` | H200 decision checkpoint and report |
| `destination` | Queue weights and city index with supporting data |
| `data` | Approved synthetic scene archive |
| `release` | All project bundles without the third-party base |
| `base` | Exact 7,160,799,872-byte Llama 2 GGJT v3 Q8_0 binary |
| `all` | Release and base |

Review [license](h200/LICENSE), [notice](h200/Notice) and [acceptable use](h200/USE_POLICY.md) before downloading Llama 2. The source deployment needs the files in their original relative paths. Run the following from a trusted source checkout.

```bash
python weights.py release --check
python weights.py base
python weights.py all --check
```

Use [SHA256SUMS](SHA256SUMS) for every distributed model and data asset. [SHA256SUMS.base](SHA256SUMS.base) covers the separate base. The [H200 backup guide](backup/README.md) restores the original job and deployment trees with exact per-file checks. To use the independent GitHub mirror, download every numbered `llama-2-7b-q8-*.zip` from the [backup release](https://github.com/ornab74/decisions_for_decisions/releases/tag/h200-backup-v1) into a new `parts` folder. Keep each ZIP intact. The version 1.0.0 source includes the reassembly utility.

```bash
python scripts/base_parts.py join parts --base llama.bin
python scripts/restore_h200.py --check --base llama.bin
```

## 4. Run from source

Use Python 3.12 for the tested build path. On Linux install the matching Tk bindings, often named `python3-tk`. Use a desktop session for the GUI. The shell examples below use a virtual environment. With Windows PowerShell, run `py -3.12 -m venv .venv` and invoke `.\.venv\Scripts\python.exe` directly in place of `python`.

```bash
git clone https://github.com/ornab74/decisions_for_decisions.git
cd decisions_for_decisions
git switch --detach v1.0.0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-client.txt waitress==3.0.2
python app.py self-test
python app.py gui
python app.py tui
```

For the original PyTorch pipeline use `python -m pip install -r requirements-live.txt`. On a GPU node first install the appropriate CUDA-enabled PyTorch wheel and verify that `torch.cuda.is_bf16_supported()` is true. The original H200 process used around 15.5 GiB of GPU memory during the observed deployment. Plan for additional headroom. A GPU is unnecessary for downloading, restoration, or the portable engine.

## 5. Local server and clients

Each service below binds to loopback by default. Choose **one** service per port. Create a private key once with `./RoadReview init` or `python live.py init`. It defaults to `~/.config/road-review/qrs.key`. Keep this outside the checkout. The command refuses to replace an existing file. On Linux use private permissions such as mode 0600. Keep system clocks synchronized.

```bash
# Installed offline CPU and frozen destination table
./RoadReview serve --destination-mode simulation

# Alternatively, original PyTorch CPU server
python live.py serve cpu --expect cpu --destination-mode simulation

# Alternatively, full calibrated GPU deployment
python live.py serve h200 --base llama.bin --expect llama --destination-mode simulation
```

Open a second terminal. Replace `cpu` with `llama` when using the original GPU model or `h200` to require a device identified as H200.

```bash
python live.py check --expect cpu
python smoke_live.py --expect cpu --rounds 2
python live.py predict --expect cpu < scenes.txt
./RoadReview gui --service --expect cpu
./RoadReview tui --service --expect cpu
```

The GUI's ordinary signed client evaluates the 28 scenes through its selected service. On the portable server these are CPU scene predictions. Use the standalone desktop or its direct `destination` command to use the frozen H200 table. Roadscanner destination-only requests to the portable service use the frozen table on the server. Full Llama mode runs each query on the selected GPU. The app does not switch engines silently.

For remote access, provision the same QRS key in private files on both endpoints through an authorized channel. Keep the service bound to the server's loopback address. Use an SSH connection you control.

```bash
ssh -NT -L 127.0.0.1:8765:127.0.0.1:8765 your-gpu-alias
```

An alternative encrypted bridge uses a separate key generated by `python live.py init --sealed --key-file /private/path/transport.key`. Provision that key privately to the service and bridge. Keep their endpoint on a private network with restrictive source rules and HTTPS. The bridge additionally needs the local QRS key.

```bash
# Server side, on loopback behind a private TLS reverse proxy
python live.py serve h200 --base llama.bin --expect llama --sealed-key /private/path/transport.key --port 8766

# Client side
python live.py bridge --expect llama --remote https://your-private-service.example --sealed-key /private/path/transport.key --destination-mode simulation
```

The bridge accepts only its authenticated, encrypted protocol from the upstream. Keep the transport key separate from the QRS key. Use a private listener and an allowlist. Do not publish an unauthenticated HTTP port, credentials, private keys or logs containing destinations.

## 6. NAZA and Roadscanner

The optional patch adds a single destination prompt to a specific NAZA revision. The normal menu remains available. Run from this repository in a POSIX shell. Start the CPU or GPU service in section 5 first. A full CPU setup also needs `requirements-live.txt` for the upstream imports and check scripts.

```bash
git clone https://github.com/ornab74/NAZA.git ../NAZA
git -C ../NAZA checkout 65914e1a5f950f8a6b43811bfd54c792ce8c4cd1
git -C ../NAZA apply --check "$PWD/integrations/naza-live.patch"
git -C ../NAZA apply "$PWD/integrations/naza-live.patch"
git clone https://github.com/ornab74/roadscanner.git ../roadscanner
git -C ../roadscanner checkout 5a56c1748801ff83032a2de86e46fae31469d80d
export PYTHONPATH="$PWD"
export ROAD_EXPECT=cpu
python ../NAZA/main.py --road-review
python check_integrations.py --expect cpu --destination
```

On a GPU update both `ROAD_EXPECT` and `--expect`. Use `--road-review-fields` for the original five observations or `ROAD_REVIEW_LIVE=1` to opt the existing scanner menu into the new prompt. The single-prompt path imports the signed client without loading the legacy local Llama backend.

For Roadscanner configure the private service environment, for example in a process-local shell on the service host. Do not commit a populated configuration file.

```bash
export QRS_LLAMA_API_URL=http://127.0.0.1:8765
export QRS_LLAMA_API_TOKEN="$(cat "$HOME/.config/road-review/qrs.key")"
```

Select the upstream `llama_local` client. The original service validates its own URL and signatures. In a container use a properly isolated service network or a local forwarding sidecar. Loopback inside one container refers to that container. The destination-only extension requires a signed `destination` and five absent or unknown observations. Partially completed scenes retain the normal review rules. The upstream consumer may show only the band. Keep the simulation warning visible and have no automated actions depend on the response.

The test imports the exact four pinned Roadscanner client functions and executes the patched NAZA command in isolation. It deliberately leaves account creation, databases, billing and the rest of the web application untouched. A signed HTTP 422 and a missing label on the incomplete example are expected.

## 7. Troubleshooting

- **No local match** means the city was absent or ambiguous. Add a region or use decimal coordinates. The lookup never guesses a device position.
- **Unexpected model fingerprint** means the configured model does not match the release. Verify its bytes and service selection before use.
- **Authentication failed** means the key or clock may differ. Check the key-file path and system time. Keep credential values out of support messages.
- **No display** means the desktop cannot open. Use `tui --plain` or install the matching Tk libraries.
- **Download failed** preserves any existing artifact. Verify available storage, normal TLS access to the model distributor and the destination filesystem.
- **Ordinary results differ from replay** because time and optional airport evidence vary. Run `replay` to reproduce the pinned Seattle reference.
