# Road review system requirements

**For the offline Linux desktop, allow 256 MiB of free RAM for the app and 400 MiB of free disk space during installation.** These are planning allowances with headroom. The actual Debian x86-64 desktop process peaked at 78.2 MiB across three launches of the published x64 package. The operating system, display server and other apps need their own resources.

The executable includes its Python runtime, desktop, terminal, model files, Seattle reference scores, local city index and time zones. It uses a CPU. No GPU, login, API key, network connection or Llama base download is required for an offline scan. Each destination result is a **simulation**. The program does not sense the road or a driver's live position.

## What to install

| Use | Requirements and suggested headroom |
|---|---|
| Linux desktop | x86-64 or 64-bit ARM, glibc and a working X11 or XWayland desktop. The build runners use Ubuntu 22.04 x64 and Ubuntu 24.04 ARM64. Aim for 256 MiB free RAM and 400 MiB disk. A 1366 × 900 or larger display is comfortable. |
| Linux terminal or CLI | Same CPU and glibc targets. No graphical session required for these commands. Allow 128 MiB free RAM. The executable comes in the same archive. |
| Windows | 64-bit Windows x64. Unpack the entire ZIP or run the per-user setup program. Allow 512 MiB free RAM and 500 MiB disk for planning. Windows memory has not been profiled here. |
| Local scanner service | Use the same executable with `init` and `serve` on loopback. Reserve additional memory if the service and a separate GUI run together. |
| Optional full Llama service | A separate Python environment, original model files and an NVIDIA GPU with CUDA and BF16 support. The H200 deployment occupied approximately 15.5 GiB of device memory during the observed run. A 24 GiB GPU is a planning suggestion for inference. Only the H200 deployment was tested. Training needs separate headroom. |

Linux binaries target glibc systems. Systems with older libraries or musl may need a source build. The installer uses Bash, coreutils and a filesystem that supports symlinks. Downloads use hard links for atomic publication. The GUI and normal terminal do not install packages on startup. See the [setup guide](LOCAL_SETUP.md) for commands, exact file names, source builds, notices and optional hardware.

## Published v1.0.0 packages

The table uses the files people download from [GitHub Releases](https://github.com/ornab74/decisions_for_decisions/releases/tag/v1.0.0). The Debian test used the published archive after downloading and verifying it. The two Ubuntu rows are the native release jobs. Their GUIs ran under Xvfb. Each row covers three fresh launches with six Seattle scans per launch and checks of all five tabs. Memory is the largest process peak. Times are medians. The system libraries bundled with the final packages take more space than the local comparison build below.

| Package and test machine | Download | Extracted on disk | GUI peak RAM | Ready | First scan | Repeat scan |
|---|---:|---:|---:|---:|---:|---:|
| [Linux x64 on Debian 13](results/linux-release.json) | 53.67 MiB | 131.95 MiB | 78.19 MiB | 1.196 s | 140.25 ms | 37.15 ms |
| [Linux x64 on Ubuntu 22.04](https://github.com/ornab74/decisions_for_decisions/releases/download/v1.0.0/RoadReview-1.0.0-Linux-x64-benchmark.json) | 53.67 MiB | 131.95 MiB | 78.06 MiB | 0.588 s | 85.38 ms | 34.60 ms |
| [Linux ARM64 on Ubuntu 24.04](https://github.com/ornab74/decisions_for_decisions/releases/download/v1.0.0/RoadReview-1.0.0-Linux-arm64-benchmark.json) | 50.13 MiB | 128.84 MiB | 76.92 MiB | 0.371 s | 54.39 ms | 32.13 ms |

For the published x64 build, budget **132 MiB** for one extracted or installed application. Keeping the 53.67 MiB archive plus both copies during installation used about 318 MiB before working space. Allow 400 MiB for a fresh install. A separate installer test on Debian verified the checksum manifest and created the per-user GUI and terminal shortcuts. The installed command reproduced the fixed Seattle result.

In the Debian run, median resident memory at startup was 61.35 MiB. Median resident memory after the first city scan was 76.09 MiB. The full six-scan and five-tab test took 2.065 seconds wall time and 1.372 CPU seconds at the median. All GUI samples reported zero swap in use. The terminal peaked at 54.38 MiB. A command-line city query peaked at 54.29 MiB, and a direct coordinate query reached 42.34 MiB. The first GUI query included a median 93.25 ms of internal work. Repeated internal calculations took 5.89 ms at the median. All 18 GUI queries returned simulated Low. User-interface times in the table also include dispatch and rendering.

A separate interactive scan of `Seattle, WA` at 20:42 Seattle time displayed **Low** with 61.2% Low, 20.7% Medium and 18.1% High across 28 scenarios. The app displayed 118 ms of internal computation. Airport weather was off. No live travel or road conditions were observed. The [signed service log](results/linux-service.json) records 32 successful request checks including expected abstentions. NAZA and Roadscanner also passed the three labels, manual review and destination-only integration checks.

Windows x64 download sizes are 27.55 MiB for the installer and 36.22 MiB for the portable ZIP. The expanded ZIP has 80,489,231 bytes of file contents before filesystem overhead. The Windows runner tested the actual installation and launched the installed program. Windows resource planning remains an estimate.

The [verification record](results/release-1.0.0.json) lists the size and SHA-256 of each of the 17 downloaded files, the corresponding source commit and the installed package checks. The [release workflow](https://github.com/ornab74/decisions_for_decisions/actions/runs/53089626407) includes the two Linux benchmarking runs and the Windows install test.

## Development comparison on Linux x86-64

Three fresh launches on a Debian GNU/Linux 13 desktop with glibc 2.41, an Intel Xeon Platinum 8573C virtual CPU, five visible logical processors and a 1364 × 1024 display. This table describes a locally packaged build of the Seattle runtime. The release jobs provide separate JSON reports for the Linux archives they create. The machines and included system libraries may differ.

| Resource | Median | Largest observed |
|---|---:|---:|
| GUI ready, before scanning | 61.35 MiB RSS | 61.56 MiB |
| GUI after the first city scan | 76.11 MiB RSS | 76.38 MiB |
| GUI peak through all five tabs | 77.90 MiB RSS | 78.09 MiB |
| Terminal, city and lattice display | 57.36 MiB peak RSS | 57.68 MiB |
| CLI, city | 57.37 MiB peak RSS | 57.70 MiB |
| CLI, decimal coordinates | 45.98 MiB peak RSS | 46.08 MiB |

| Time | Median | Range |
|---|---:|---:|
| Process launch to visible, verified GUI | 1.133 s | 0.840–1.313 s |
| First Seattle scan through GUI update | 144.12 ms | 130.19–177.43 ms |
| Next five scans per launch through GUI update | 56.64 ms | 48.33–69.94 ms |
| First simulation inside that GUI | 88.06 ms | 83.54–115.98 ms |
| Subsequent simulation inside that GUI | 9.04 ms | 5.02–16.09 ms |
| Whole GUI workload, six scans and five tabs | 2.111 s wall clock | 1.684–2.353 s |
| Whole GUI workload, user plus system CPU time | 1.002 CPU seconds | 0.753–1.342 CPU seconds |

The first local scan at 04:31:34 UTC on 1 January 2027 returned simulated Low for Seattle, WA with shares 61.25% Low, 20.65% Medium and 18.10% High. All 18 GUI scans completed, each with the same 28 saved conditional model rows, local traffic and lattice calculations and no weather feed. The GUI also returned Medium for the rain scene, withheld an incomplete scene, loaded motion, checked the bundled files and opened Session. The original fixed-time replay has different shares. Run `./RoadReview replay` for the frozen 03:57 UTC case.

The comparison build loaded all 161,662 city records as Python objects. Its median GUI peak was 167.48 MiB, and the median first scan took 1,055.94 ms. Using sorted name codes and row offsets cut the median peak by **53.5%** and the median first scan by **86.4%** here. Both builds returned the same rows in the same order for all 141,530 normalized names. These are sequential measurements on a shared machine. The timing differences include variation in load and filesystem caches. Startup to a verified window varied independently of the city lookup.

## Disk usage of the comparison build and optional files

| Item | Size |
|---|---:|
| Locally measured x64 tar.gz | 45,254,238 bytes, 43.16 MiB |
| Extracted, apparent size including directories and links | 114,749,251 bytes, 109.43 MiB |
| Extracted, allocated on the test filesystem | 117,542,912 bytes, 112.10 MiB |
| Download, unpacked folder and installed copy together | About 267 MiB before extra working space |
| Test profile storage after exit | At most 348,160 allocated bytes per clean GUI profile |
| Portable model and location files, already bundled | 6,642,674 bytes |
| Optional `weights release` files | 83,976,018 bytes |
| Optional Llama base alone | 7,160,799,872 bytes |
| Optional `weights all` files, including base | 7,244,775,890 bytes |

One MiB is 1,048,576 bytes. The optional downloader writes a temporary file and verifies it before linking the final file. Each separate download folder or retained application version uses additional space. A full restore from the eight backup ZIPs can briefly hold three large copies, including the ZIP payloads, the assembled binary and the restored project. Allow at least 23 GB free for that route, plus room for Python, dependencies and any new training outputs. The normal installer needs none of these additional models.

## Repeat the measurements

In the extracted Linux directory, run this command from a graphical terminal. It opens a window, runs the offline scan workload, closes it and prints JSON. No Python installation is needed.

```bash
./RoadReview gui-benchmark > gui-measurement.json
```

For a full comparison use Python 3.11 or later, the included source and an extracted release. Replace the two example paths. The script reads each file in the internal manifest and runs the application only if verification passes. Verify the download against the release checksum first.

```bash
python3 scripts/measure_linux.py /path/to/RoadReview/RoadReview \
  --archive /path/to/RoadReview-1.0.0-Linux-x64.tar.gz \
  --repeats 3 > measurements.json
```

The script isolates the home directory for each process and uses Linux `wait4` for peak resident memory and CPU time. It reads `/proc/self/status` at GUI milestones. RSS includes shared pages mapped by that process. It excludes the separate desktop server, the measurement script and unrelated services. Launch timing includes model verification. Submit-to-update timing includes dispatch, Tk polling and pending widget layout. The internal timer includes place resolution and simulation. A fresh process can benefit from the operating system's file cache. The benchmark neither flushes the cache nor represents continuous use over days.

- [Local compact build log](results/linux-local.json) and [earlier lookup log](results/linux-before.json)
- [Measurement script](scripts/measure_linux.py) and [GUI workload](gui_smoke.py)
- [City record comparison](scripts/index_places.py) and [inference parity](results/parity.json)
- [Native build workflow](.github/workflows/desktop.yml) and [release assets](https://github.com/ornab74/decisions_for_decisions/releases/tag/v1.0.0)
