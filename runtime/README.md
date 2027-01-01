# Local inference dependencies

The launchers include a native `uv 0.13.9` installer and a read-only copy of the worker source. The installer obtains CPython 3.12.14 and a separate virtual environment on the first **Install and activate**, `setup` or `/download` operation. A normal scan does not run an installer. Desktop dependencies are listed separately in [requirements-build.txt](../requirements-build.txt).

| Target | Requirements with allowed wheel hashes | Backend |
|---|---|---|
| Windows x64, Linux x64 and Linux ARM64 | [CPU](cpu.txt) | `torch==2.16.0+cpu` |
| Windows x64 | [NVIDIA CUDA](windows-cu128.txt) | `torch==2.11.0+cu128` |
| Linux x64 and Linux ARM64 | [NVIDIA CUDA](linux-cu128.txt) | `torch==2.11.0+cu128` |

All engines use NumPy 2.3.5. The installer requests only binary wheels and passes `--require-hashes` to `uv pip install`. The SHA-256 digest of the lock file contributes to the engine directory name. A lock change gets a separate environment. These files can include hashes for additional architectures supplied by a distribution. The interpreter and wheel tags select the native package.

To review dependency availability without installing a CUDA environment, run the following on a Linux source machine with Python 3.12. Use `runtime/windows-cu128.txt` on Windows. A dry run resolves dependencies only. A real GPU test also requires an NVIDIA machine and the model files.

```bash
uv --no-config pip install --dry-run --python 3.12 \
  --only-binary :all: --require-hashes --torch-backend cu128 \
  -r runtime/linux-cu128.txt
```

To review a future lock refresh from a POSIX shell, resolve into a **new** file, compare every change, and test installation and inference on each target. The resolution below uses the same settings as the original lock generation. Transitive versions can change as indexes evolve.

```bash
printf 'torch==2.16.0+cpu\nnumpy==2.3.5\n' |
  uv --no-config pip compile --only-binary :all: --no-header --no-annotate \
    --python-platform x86_64-manylinux_2_28 --python-version 3.12.14 \
    --torch-backend cpu --generate-hashes --no-emit-index-url \
    --output-file candidate-cpu.txt -
```

Repeat with `aarch64-manylinux_2_28` and `x86_64-pc-windows-msvc`. For CUDA, use `torch==2.11.0+cu128` and `--torch-backend cu128`. Check the full post-installation result with [scripts/check_local.py](../scripts/check_local.py). The [source worker](../worker.py) separately verifies the base and the project checkpoint. The Python environments belong in the per-user app directory and should never be checked into Git.
