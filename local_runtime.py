"""Install the isolated CPU or NVIDIA engine, separately from model files."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FROZEN = bool(getattr(sys, "frozen", False))
WINDOWS = os.name == "nt"
PYTHON = "3.12.14"
DEVICES = ("auto", "cpu", "cuda")
WORKER_FILES = (
    "worker.py",
    "route_llama.py",
    "route_probe.py",
    "route_features.py",
    "grid_llama.py",
    "grid_spec.py",
    "grid_model.py",
    "road.py",
    "scan_llama.py",
    "llama.py",
    "selector.py",
    "scene_policy.py",
    "screen.py",
    "simulate.py",
    "variants.py",
    "weights.py",
)


def home():
    if os.getenv("ROAD_REVIEW_HOME"):
        return Path(os.environ["ROAD_REVIEW_HOME"]).expanduser().absolute()
    if WINDOWS:
        return (
            Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData/Local"))
            / "RoadReview"
        )
    return (
        Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local/share")) / "road-review"
    )


def settings(models=None, device=None):
    config = home() / "local.json"
    saved = {}
    if config.is_file():
        try:
            saved = json.loads(config.read_text(encoding="utf-8"))
            if not isinstance(saved, dict):
                saved = {}
        except (OSError, ValueError):
            saved = {}
    folder = (
        models or os.getenv("ROAD_MODELS") or saved.get("models") or home() / "models"
    )
    choice = device or saved.get("device", "auto")
    if choice not in DEVICES:
        raise ValueError("Choose auto, cpu or cuda")
    return Path(folder).expanduser().absolute(), choice


def save(models, device):
    base = home()
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=base, delete=False
    ) as f:
        json.dump({"models": str(models), "device": device}, f)
    os.replace(f.name, base / "local.json")


def lockfile(backend):
    name = (
        "cpu" if backend == "cpu" else ("windows-cu128" if WINDOWS else "linux-cu128")
    )
    return ROOT / "runtime" / (name + ".txt")


def engine_folder(backend):
    checksum = hashlib.sha256(lockfile(backend).read_bytes()).hexdigest()[:12]
    return home() / "engines" / f"py{PYTHON}-{backend}-{checksum}"


def interpreter(backend):
    return engine_folder(backend) / ("Scripts/python.exe" if WINDOWS else "bin/python")


def prepared(backend):
    return (
        interpreter(backend).is_file() and (engine_folder(backend) / ".ready").is_file()
    )


def source_runtime():
    return not FROZEN and importlib.util.find_spec("torch") is not None


def backend_for(device):
    if device not in DEVICES:
        raise ValueError("Unknown device")
    if device != "auto":
        return device
    if prepared("cuda"):
        return "cuda"
    if prepared("cpu"):
        return "cpu"
    if shutil.which("nvidia-smi"):
        try:
            probe = subprocess.run(
                ["nvidia-smi", "-L"],
                timeout=8,
                check=False,
                capture_output=True,
                **process_options(),
            )
            if probe.returncode == 0 and b"GPU " in probe.stdout:
                return "cuda"
        except (OSError, subprocess.TimeoutExpired):
            pass
    return "cpu"


def runtime(device):
    if source_runtime():
        return Path(sys.executable)
    backend = backend_for(device)
    if prepared(backend):
        return interpreter(backend)
    if device == "cpu" and prepared("cuda"):
        return interpreter("cuda")
    raise RuntimeError(
        "Engine missing. Open Models and install, run /download in the TUI, or use setup."
    )


def process_options():
    # The frozen launcher's libraries must not override the worker's Python,
    # OpenSSL or Torch libraries. No service keys are passed to the worker.
    allowed = {
        "HOME",
        "PATH",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
        "HOMEDRIVE",
        "HOMEPATH",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "PATHEXT",
        "COMSPEC",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "LANG",
        "LC_ALL",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "CUDA_PATH",
        "NVIDIA_VISIBLE_DEVICES",
        "OMP_THREAD_LIMIT",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "ROAD_THREADS",
    }
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    ld = os.getenv("LD_LIBRARY_PATH_ORIG" if FROZEN else "LD_LIBRARY_PATH")
    if ld:
        env["LD_LIBRARY_PATH"] = ld
    env.update(
        OPENBLAS_NUM_THREADS="1",
        UV_PYTHON_INSTALL_DIR=str(home() / "python"),
        UV_NO_PROGRESS="1",
        UV_HTTP_TIMEOUT="300",
        UV_LINK_MODE="copy",
    )
    return {"env": env, "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}


def uv_path():
    if FROZEN:
        return ROOT / "runtime" / ("uv.exe" if WINDOWS else "uv")
    program = shutil.which("uv")
    if not program:
        raise RuntimeError("Install the source requirements or uv to set up PyTorch.")
    return Path(program)


def install(device, progress, stopped=None):
    """The only call that can fetch executable dependencies. Never run from a scan."""
    if source_runtime():
        progress("Using this Python environment", 1, 1)
        return
    backend = backend_for(device)
    if prepared(backend):
        return
    folder = engine_folder(backend)
    folder.parent.mkdir(parents=True, exist_ok=True)
    uv = uv_path()
    command = [
        str(uv),
        "--no-config",
        "--no-cache",
        "--system-certs",
        "--color",
        "never",
    ]

    def run(args):
        with subprocess.Popen(
            [*command, *map(str, args)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            **process_options(),
        ) as proc:
            try:
                while True:
                    if stopped is not None and stopped.is_set():
                        raise RuntimeError("Runtime installation cancelled")
                    try:
                        _, error = proc.communicate(timeout=0.5)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                proc.terminate()
                proc.communicate()
                raise
        if proc.returncode:
            message = next(
                (v.strip() for v in error.splitlines() if "error:" in v.lower()),
                "",
            )
            raise RuntimeError(
                f"Runtime setup failed. {message[:220] or 'Check your connection and disk space.'}"
            )

    progress(f"Installing Python {PYTHON}", 0, 3)
    run(["python", "install", "--no-bin", "--no-registry", PYTHON])
    run(["venv", "--managed-python", "--python", PYTHON, "--allow-existing", folder])
    progress(f"Downloading verified PyTorch wheels for {backend.upper()}", 1, 3)
    run(
        [
            "pip",
            "install",
            "--python",
            interpreter(backend),
            "--only-binary",
            ":all:",
            "--require-hashes",
            "--torch-backend",
            "cpu" if backend == "cpu" else "cu128",
            "-r",
            lockfile(backend),
        ]
    )
    progress("Checking the inference engine", 2, 3)
    probe = subprocess.run(
        [
            str(interpreter(backend)),
            "-I",
            "-c",
            "import torch, numpy; print(torch.__version__)",
        ],
        check=False,
        capture_output=True,
        text=True,
        **process_options(),
    )
    if probe.returncode:
        raise RuntimeError(
            "PyTorch did not start. Check disk space and the system runtime libraries "
            "(Microsoft Visual C++ x64 Redistributable on Windows)."
        )
    (folder / ".ready").write_text(probe.stdout.strip(), encoding="ascii")
    progress(f"PyTorch {probe.stdout.strip()} installed", 3, 3)
