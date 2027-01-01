# Hardware and disk requirements for Road review 3.0

**Plan for a 64-bit system with 16 GiB of RAM, a local SSD and 12 GB free for CPU setup.** For an NVIDIA installation, allow 26 GB of free disk and check that the GPU and driver support the CUDA 12.8 PyTorch distribution. These are planning allowances. They include room for installation and system use. They are not measured minimum requirements.

The earlier 78.2 MiB Linux result applies only to [v1.0.0](https://github.com/ornab74/decisions_for_decisions/blob/v1.0.0/REQUIREMENTS.md). That app integrated stored H200 scores for destinations and used a separate lightweight scene model. **Version 3 runs all 32 blocks of the 7B Llama backbone on every valid destination, with a trained dense attention projection and spatial classifier.** The interface and the model worker are separate processes. Looking only at the window's process understates total memory.

## Platforms

| Target | Processor and system | Practical notes |
|---|---|---|
| Linux x64 | 64-bit x86, modern glibc, built on Ubuntu 22.04 | A CPU with AVX2 or better and at least four cores is preferable. Native BF16 can help. |
| Linux ARM64 | 64-bit aarch64, built on Ubuntu 24.04 ARM64 | CPU inference uses a streaming path. Small boards may take many minutes per scan. |
| Windows x64 | 64-bit Windows, per-user installer or portable ZIP | PyTorch may need the Microsoft Visual C++ x64 Redistributable. A short, local model path is helpful. |
| NVIDIA CUDA | Compatible NVIDIA driver, GPU and PyTorch CUDA 12.8 wheel | Choose NVIDIA GPU or `--device cuda`. Explicit CUDA mode stops if the selected engine cannot use the GPU. |
| GUI | Desktop session, Tk/X11 or XWayland on Linux | A 1366 × 900 or larger display is comfortable. The desktop scales down on smaller screens. |
| Terminal, CLI or scanner | No graphical login required | The TUI has the same model memory and disk requirements as the GUI. |

The GUI and terminal share files. They each start their own worker if run concurrently. Closing an unused interface can free a considerable amount of memory. For scanner integrations, a single signed service can handle sequential requests from both clients.

## Measurements of the installed application

The Linux measurement runs a GUI simulation for Seattle, one for London, a Rain scene and an incomplete scene. It checks the motion tab and verifies the model files. A separate terminal process submits Seattle again. The test rejects identical hidden states or raw spatial outputs across the two cities, even if their execution IDs differ. It does not require a particular band.

See the [release benchmarks](https://github.com/ornab74/decisions_for_decisions/releases/tag/v3.0.0) for process memory, timing and file sizes. Both Linux architectures include an independent JSON log.

### Published Linux CPU builds

These are measurements of the installed 3.0.0 packages on the release runners. The GUI timings exclude initial loading. Terminal timing includes startup. The memory numbers sum each interface and its active worker. The installed figures include 7,236,196,898 model bytes and the allocated package, private Python and library directories. They exclude the download archive.

| Release benchmark | GUI peak | Terminal peak | GUI Seattle | GUI London | Terminal Seattle | Installed |
|---|---:|---:|---:|---:|---:|---:|
| [Linux x64](https://github.com/ornab74/decisions_for_decisions/releases/download/v3.0.0/RoadReview-3.0.0-Linux-x64-benchmark.json) | 2,132.4 MiB | 2,115.4 MiB | 7.22 s | 6.98 s | 11.79 s | 8.51 GB |
| [Linux ARM64](https://github.com/ornab74/decisions_for_decisions/releases/download/v3.0.0/RoadReview-3.0.0-Linux-arm64-benchmark.json) | 3,223.4 MiB | 3,184.0 MiB | 19.86 s | 19.28 s | 24.95 s | 8.32 GB |

The x64 runner identified an AMD EPYC 9V45. The ARM runner did not report a CPU model. The [release verification](results/release-3.0.0.json) ties each log to its archive digest. The Windows installer also passed the GUI and terminal checks. We have no equivalent Windows memory measurement.

### Local development host

The [four-city Linux desktop session](results/v3-local-linux.json) used the local packaged x64 candidate with Tk 8.6 and a separate PyTorch 2.16 CPU worker using four threads and BF16. The combined peak was **2,141.1 MiB**, sampled every 200 ms from the two processes. The window alone reached 104.1 MiB. The worker's separate peak was 2,051.9 MiB. Their maxima occurred at different times. Wall times after loading were 134.68 s for London, 121.76 s for Sydney, 111.00 s for Seattle and 148.84 s for Tokyo.

The local host was also doing an independent model audit during these scans. Its CPU quota was four cores. The other audit and scanner processes are excluded from the GUI memory figures and competed for CPU time. The locally built archive was 55.74 MiB and extracted to 136.5 MiB. The complete installed CPU stack used about **8.48 GB**, adding the actual model file lengths to allocated application, engine and Python space. This local candidate used a system Tk build for the desktop. The release workflow packages each target independently.

The first scan can be slower when the kernel has to read the file from disk. Background work, the selected precision, processor instructions, thread count, available memory and storage throughput all affect the result. Compare machines using the exact runtime, file hashes and numbers in each benchmark. The [version 2 measurements](https://github.com/ornab74/decisions_for_decisions/blob/v2.0.0/REQUIREMENTS.md) covered a different workload of 28 hypothetical scenes.

## Disk

| Item | Size or allowance |
|---|---:|
| Llama 2 7B Q8_0 base | 7,160,799,872 bytes |
| Trained H200 decision checkpoint | 75,367,623 bytes |
| Training and calibration report | 29,403 bytes |
| **Weight directory total** | **7,236,196,898 bytes, about 6.74 GiB** |
| Linux x64 private CPU Python and libraries in the local test | About 1.01 GiB allocated |
| Spatial classifier | 49,670 bytes, already in the application |
| CPU setup allowance including transfer and installation space | 12 GB free |
| NVIDIA setup allowance including CUDA libraries | 26 GB free |

The private runtime, application and the model directory are separate. A second CPU or GPU runtime can share the same 7,236,196,898 bytes of downloaded model files. The application bundles both the queue readout and the offline geography index. Its training archive, the 28-scenario table and historical prediction files are excluded. Generated training activations occupy additional space only for users reproducing training from source.

## What the CPU holds in memory

The worker hashes the complete file when loading it and uses a read-only mapping. It retains embeddings, the final block, the trained projection and task heads. It reconstructs earlier blocks from Q8_0 one at a time. As it advances, the OS can reclaim clean pages. Linux also receives an explicit hint to drop consumed mapping pages. The OS may still cache those bytes, helping later scans. A single snapshot of resident memory cannot tell you the total bytes read or the size of the model.

Each destination embeds one tokenized prefix plus 162 continuous site tokens. The prefix length depends on the city name, coordinates and local clock. Two copies of the same 81-cell field are advanced in separate attention graphs. No prior scan's activations are reused. The total may be shorter than the version 2 scene workload but still uses all transformer blocks and the original base file.

The worker streams dequantized layers on CPU. A 7.16 GB base file can therefore coexist with a lower peak resident set. Part of the model may also be cached by the operating system outside the memory reported for this pair of processes. A low memory reading from the desktop window alone says little about model execution. The [independent operator trace](results/v3-grid-audit.json) checks matrix calls and actual tensors.

## GPU memory and validation

At initialization, 18 GiB or more of free CUDA memory selects resident weights. Below that threshold the worker attempts to stream the earlier layers while retaining the embedding and final classifier block. **18 GiB is a placement rule.** Neither a minimum VRAM requirement nor a throughput figure has been established for the desktop CUDA build. The original H200 implementation used about 15.5 GiB in the observed deployment. For a new purchase, measure on the intended hardware before relying on that historical figure.

The packaged engine uses native BF16 where supported and FP16 otherwise, with a full-precision final readout. The release checks resolve the pinned GPU dependency set. The development machine has no CUDA device. Verified CPU behavior and successful CUDA dependency resolution do not validate hardware execution. To check a CUDA machine, install with `setup --device cuda`, then run `self-test --device cuda` and a destination scan. Confirm `backend.engine` is `cuda` and `backend.device` contains the expected GPU name. The optional source check `python scripts/check_local.py --device cuda` also compares scores with the original H200 reference after the run.

## Repeat the Linux measurements

Use a complete extracted v3 archive with `MANIFEST.sha256`, the matching source checkout and an installed CPU engine. Run in a desktop session or under `xvfb-run -a -s '-screen 0 1366x900x24'`. The script uses the Python standard library. It does not fetch weights.

```bash
python3 scripts/measure_linux.py /path/to/RoadReview/RoadReview \
  --archive /path/to/RoadReview-3.0.0-Linux-x64.tar.gz \
  --models /path/to/models --device cpu --output measurements.json
```

The [measurement script](scripts/measure_linux.py) verifies the app manifest and samples resident memory for the launcher and its descendants every 100 ms. It records their largest simultaneous sum, separate sampled peaks, CPU time, system metadata, disk allocation and artifact digests. The [GUI exercise](gui_smoke.py) issues two destination scans, a Rain scene and an incomplete scene. It visits the motion, verification and session tabs. A separate terminal process then evaluates Seattle and displays the predicted bands. The test checks that all three destination receipts carry distinct execution IDs.

Sampling can miss short peaks. Shared pages can count twice in summed RSS. Kernel file cache outside the process mappings, the desktop server, the profiler itself and GPU VRAM are excluded. GUI timing includes widget dispatch and redraw. Warm scans reuse a loaded model. Results remain simulated and must never be treated as evidence of actual road conditions.

[Setup guide](LOCAL_SETUP.md) · [Native build workflow](.github/workflows/desktop.yml) · [Release files](https://github.com/ornab74/decisions_for_decisions/releases/tag/v3.0.0) · [Previous v1 measurement logs](results/linux-release.json)
