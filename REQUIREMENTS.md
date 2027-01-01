# Hardware and disk requirements for Road review 2.0

**Plan for a 64-bit system with 16 GiB of RAM, a local SSD and 12 GB free for CPU setup.** For an NVIDIA installation, allow 26 GB of free disk and check that the GPU and driver support the CUDA 12.8 PyTorch distribution. These are planning allowances. They include room for installation and system use. They are not measured minimum requirements.

The earlier 78.2 MiB Linux result applies only to [v1.0.0](https://github.com/ornab74/decisions_for_decisions/blob/v1.0.0/REQUIREMENTS.md). That app integrated stored H200 scores for destinations and used a separate lightweight scene model. **Version 2 runs the original 7B Llama backbone with the learned decision parameters every time.** The interface and the model worker are separate processes. Looking only at the window's process understates total memory.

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

Each Linux test runs two fresh 28-scenario GUI scans, two individual scene scans, the motion tab, another model verification and a separate 28-scenario terminal run. The Linux RAM values below are **combined, simultaneously sampled RSS** for the interface and the actual inference worker. The Windows job times one fresh destination through each interface. The GUI timings for Windows cover the forward pass. Linux measurements cover submission through display.

| CPU test | Peak GUI + worker | Peak TUI + worker | GUI scan after loading | TUI scan including load |
|---|---:|---:|---:|---:|
| [Linux x64, FP32](results/v2-linux-x64.json) | 3,093.4 MiB | 2,996.3 MiB | 93.58 s and 94.50 s | 100.42 s |
| [Linux ARM64, FP32](results/v2-linux-arm64.json) | 3,380.7 MiB | 3,375.5 MiB | 69.67 s and 69.51 s | 74.48 s |
| [Windows x64, FP32](https://github.com/ornab74/decisions_for_decisions/actions/runs/53093369377/job/164409792125) | Unmeasured | Unmeasured | 75.74 s | 87.70 s |
| [Local Debian x64, BF16](results/linux-llama-local.json) | 2,169.5 MiB | 2,125.3 MiB | 237.13 s and 286.41 s | 322.35 s |

The first three rows are installed builds from the [v2.0.0 release workflow](https://github.com/ornab74/decisions_for_decisions/actions/runs/53093369377). Linux GUI startup took 7.77 seconds on x64 and 5.51 seconds on ARM64. The Windows TUI reported 77.6 seconds for inference and 87.70 seconds for the destination request, including model load. The Linux TUI measurements additionally cover process launch and shutdown.

The CPU, selected numerical precision, file cache and background load affect performance. On other runners a [pre-release Windows x64 BF16 run](https://github.com/ornab74/decisions_for_decisions/actions/runs/53092111489/job/164405778614) took 28.25 seconds per GUI forward pass. Earlier [Linux x64](https://github.com/ornab74/decisions_for_decisions/actions/runs/53092343663/job/164406536847) and [Linux ARM64](https://github.com/ornab74/decisions_for_decisions/actions/runs/53092343663/job/164406536519) runs peaked at 3,149.1 and 3,395.7 MiB respectively. These comparisons cannot isolate an operating-system effect.

The fourth row records a separate pre-release build on a shared Xeon Platinum 8573C with a four-CPU quota and 16 GiB memory limit. Other checks ran concurrently. Startup took 40.79 seconds. The GUI process alone peaked at 74.4 MiB, while its worker peaked at 2,097.9 MiB. Their individual peaks occurred at different times. The full run produced three distinct destination execution IDs. The [measurement log](results/linux-llama-local.json) includes the hashes of that build and timestamps for both GUI scans.

We also [ran the downloaded x64 release](results/v2-local-installed.json) on the shared Debian host. The GUI took 330.9 seconds after loading and the TUI took 470.72 seconds including load. A separate signed integration run overlapped both. Sampling during these scans found combined RSS as high as 2,163.5 MiB for the GUI and 2,125.9 MiB for the terminal. Sampling began after startup and missed early layers, so the full-run measurements in the table are better for capacity planning.

## Disk

| Item | Size or allowance |
|---|---:|
| Llama 2 7B Q8_0 base | 7,160,799,872 bytes |
| Trained H200 decision checkpoint | 75,367,623 bytes |
| Training and calibration report | 29,403 bytes |
| **Weight directory total** | **7,236,196,898 bytes, about 6.74 GiB** |
| Linux x64 private CPU Python and libraries in the local test | About 1.01 GiB allocated |
| Extracted v2.0.0 Linux x64 application | 167.2 MiB allocated |
| Extracted v2.0.0 Linux ARM64 application | 158.4 MiB allocated |
| Linux ARM64 private CPU Python and libraries | About 854 MiB allocated |
| CPU setup allowance including transfer and installation space | 12 GB free |
| NVIDIA setup allowance including CUDA libraries | 26 GB free |

Using model file sizes plus allocated application and runtime space, the installed CPU stack totaled about **8.50 GB on Linux x64** and **8.30 GB on Linux ARM64**, excluding the downloaded archive. These figures use GB for decimal bytes and GiB for binary bytes. The weights are identical across devices. Installing both engines adds runtime files but needs only one model directory. On Linux, a per-user installation and a retained extracted archive occupy separate space. The download staging file is on the same filesystem as its final destination. Verify available space on **both drives** when the models and runtime are in different locations. Choose a filesystem that supports files larger than 4 GiB.

## What the CPU holds in memory

The worker hashes the complete file when loading it and uses a read-only mapping. It retains embeddings, the final block, the trained projection and task heads. It reconstructs earlier blocks from Q8_0 one at a time. As it advances, the OS can reclaim clean pages. Linux also receives an explicit hint to drop consumed mapping pages. The OS may still cache those bytes, helping later scans. A single snapshot of resident memory cannot tell you the total bytes read or the size of the model.

The input grid has 28 hypothetical scenes and 25 distinct field probes. The worker recomputes its 2,178 prompt tokens each scan. A request-local prefix tree avoids duplicate projections for identical histories. It has 1,014 nodes on this suite. The model never needs 28 separate copies of the base. The final attention projection is a learned dense 4,096 by 4,096 FP32 matrix.

The [fresh CPU comparison](results/llama-local-cpu.json) used PyTorch 2.16.0+cpu, BF16, four CPU threads and the specified base and checkpoint hashes. Two full forward passes took about 173 and 196 seconds on that shared machine. Timing excludes installation, process creation and initial model verification. It varies significantly with memory bandwidth, host load, processor capabilities and OS file cache. A CPU without native BF16 can require more working memory for FP32 matrix operations.

## GPU memory and validation

At initialization, 18 GiB or more of free CUDA memory selects resident weights. Below that threshold the worker attempts to stream the earlier layers while retaining the embedding and final classifier block. **18 GiB is a placement rule.** Neither a minimum VRAM requirement nor a throughput figure has been established for the desktop CUDA build. The original H200 implementation used about 15.5 GiB in the observed deployment. For a new purchase, measure on the intended hardware before relying on that historical figure.

The packaged engine uses native BF16 where supported and FP16 otherwise, with a full-precision final readout. The release checks resolve the pinned GPU dependency set. The development machine has no CUDA device. Verified CPU behavior and successful CUDA dependency resolution do not validate hardware execution. To check a CUDA machine, install with `setup --device cuda`, then run `self-test --device cuda` and a destination scan. Confirm `backend.engine` is `cuda` and `backend.device` contains the expected GPU name. The optional source check `python scripts/check_local.py --device cuda` also compares scores with the original H200 reference after the run.

## Repeat the Linux measurements

Use a complete extracted v2 archive with `MANIFEST.sha256`, the matching source checkout and an installed CPU engine. Run in a desktop session or under `xvfb-run -a -s '-screen 0 1366x900x24'`. The script uses the Python standard library. It does not fetch weights.

```bash
python3 scripts/measure_linux.py /path/to/RoadReview/RoadReview \
  --archive /path/to/RoadReview-2.0.0-Linux-x64.tar.gz \
  --models /path/to/models --device cpu --output measurements.json
```

The [measurement script](scripts/measure_linux.py) verifies the app manifest and samples resident memory for the launcher and its descendants every 100 ms. It records their largest simultaneous sum, separate sampled peaks, CPU time, system metadata, disk allocation and artifact digests. The [GUI exercise](gui_smoke.py) issues two destination scans, a Rain scene and an incomplete scene. It visits the motion, verification and session tabs. A separate terminal process then evaluates the same destination and displays the occupancy grid. The test checks that all three destination receipts carry distinct execution IDs.

Sampling can miss short peaks. Shared pages can count twice in summed RSS. Kernel file cache outside the process mappings, the desktop server, the profiler itself and GPU VRAM are excluded. GUI timing includes widget dispatch and redraw. Warm scans reuse a loaded model. Results remain simulated and must never be treated as evidence of actual road conditions.

[Setup guide](LOCAL_SETUP.md) · [Native build workflow](.github/workflows/desktop.yml) · [Release files](https://github.com/ornab74/decisions_for_decisions/releases/tag/v2.0.0) · [Previous v1 measurement logs](results/linux-release.json)
