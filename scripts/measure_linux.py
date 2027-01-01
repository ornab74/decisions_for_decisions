"""Measure actual local scans, including both the frozen UI and the PyTorch worker."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def disk(root):
    inodes, file_bytes, allocated = set(), 0, 0
    if root.exists():
        for path in (root, *root.rglob("*")):
            stat = path.lstat()
            key = stat.st_dev, stat.st_ino
            if key not in inodes:
                file_bytes += stat.st_size
                allocated += stat.st_blocks * 512
                inodes.add(key)
    return {"apparent_bytes": file_bytes, "allocated_bytes": allocated}


def sample(pid):
    """Return {pid: resident KiB} for the launcher and its complete process tree."""
    root = Path(f"/proc/{pid}")
    memory = {}
    try:
        for line in (root / "status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                memory[pid] = int(line.split()[1])
                break
        # The packaged app launches one direct worker, even when the
        # kernel omits /proc/PID/task/TID/children (CONFIG_CHECKPOINT_RESTORE).
        children = set()
        if (root / "task" / str(pid) / "children").exists():
            for task in (root / "task").iterdir():
                try:
                    children.update((task / "children").read_text().split())
                except (FileNotFoundError, ProcessLookupError):
                    continue
        else:
            for stat in Path("/proc").glob("[0-9]*/stat"):
                try:
                    if int(stat.read_bytes().rsplit(b") ", 1)[1].split()[1]) == pid:
                        children.add(stat.parent.name)
                except (PermissionError, FileNotFoundError, ProcessLookupError):
                    continue
        for child in children:
            memory.update(sample(int(child)))
    except (FileNotFoundError, ProcessLookupError):
        pass
    return memory


def measure(binary, command, options):
    with tempfile.TemporaryFile() as src, tempfile.TemporaryFile() as out:
        if command == "tui":
            src.write(b"Seattle, WA\n/grid\n/quit\n")
            src.seek(0)
        start = time.monotonic_ns()
        env = os.environ.copy()
        env["ROAD_REVIEW_LAUNCH_NS"] = str(start)
        args = [str(binary), command, *options]
        if command == "tui":
            args.append("--plain")
        peak = gui = engine = samples = 0
        with subprocess.Popen(args, env=env, stdin=src, stdout=out) as process:
            while True:
                mem = sample(process.pid)
                parent = mem.get(process.pid, 0)
                gui = max(gui, parent)
                engine = max(engine, sum(mem.values()) - parent)
                peak = max(peak, sum(mem.values()))
                samples += 1
                done, code, usage = os.wait4(process.pid, os.WNOHANG)
                if done:
                    process.returncode = os.waitstatus_to_exitcode(code)
                    break
                if time.monotonic_ns() - start > 3600 * 10**9:
                    process.kill()
                    raise TimeoutError("One local test exceeded one hour")
                time.sleep(0.10)
            if process.returncode:
                raise RuntimeError(f"{command} exited with code {process.returncode}")
        if not engine:
            raise RuntimeError("No local worker was measured")
        result = {
            "wall_ms": round((time.monotonic_ns() - start) / 1e6, 2),
            "user_cpu_ms": round(usage.ru_utime * 1000, 2),
            "system_cpu_ms": round(usage.ru_stime * 1000, 2),
            "peak_combined_rss_kib": peak,
            "peak_interface_rss_kib": gui,
            "peak_worker_rss_kib": engine,
            "samples": samples,
            "major_faults": usage.ru_majflt,
        }
        out.seek(0)
        body = out.read().decode("utf-8")
        if command == "gui-benchmark":
            result["gui"] = json.loads(body)
            if len(result["gui"]["scans"]) != 2:
                raise ValueError("Incomplete GUI check")
        else:
            receipt = re.search(r"Scan ([0-9a-f]{24})", body)
            if not receipt or "81 cells" not in body or "32 layers" not in body:
                raise ValueError("TUI did not complete a local Llama pass")
            result["scan_id"] = receipt.group(1)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--output", type=Path, help="write only the structured report here")
    p.add_argument("--models", type=Path)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if sys.platform != "linux" or not os.getenv("DISPLAY"):
        p.error("Run on a Linux desktop or under xvfb-run")
    binary = args.executable.resolve(strict=True)
    root = binary.parent
    resources = root / "_internal"
    if binary.name != "RoadReview" or not (root / "MANIFEST.sha256").is_file():
        p.error("Select a packaged executable in a complete extracted folder")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "MANIFEST.sha256"], cwd=root, check=True
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from local_runtime import home, settings
    from weights import BUNDLES

    folder, _ = settings(args.models, args.device)
    options = ["--device", args.device, "--models", str(folder)]
    cpu = next(
        (
            line.partition(":")[2].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "unknown",
    )
    limits = {}
    for name in ("cpu.max", "memory.max"):
        limit = Path("/sys/fs/cgroup") / name
        if limit.is_file():
            limits[name] = limit.read_text().strip()
    report = {
        "task": "Seattle and London GUI grid simulations, Rain and Incomplete scene scans, motion, model verification and one TUI Seattle simulation.",
        "measurement": "Summed live RSS of parent and all children sampled every 100 ms. Includes mapped pages and may count shared pages twice. Excludes kernel file cache outside the processes and GPU VRAM.",
        "environment": {
            "os": platform.freedesktop_os_release()["PRETTY_NAME"],
            "architecture": platform.machine(),
            "libc": platform.libc_ver(),
            "cpu": cpu,
            "logical_cpus_visible": len(os.sched_getaffinity(0)),
            "cgroup_v2": limits,
            "requested_device": args.device,
        },
        "disk": {
            "package": disk(root),
            "engines": disk(home() / "engines"),
            "python": disk(home() / "python"),
            "model_bytes": sum(
                (folder / path).stat().st_size for path in BUNDLES["inference"]
            ),
        },
        "exe_sha256": digest(binary),
        "manifest_sha256": digest(root / "MANIFEST.sha256"),
        "worker_sha256": digest(resources / "engine" / "worker.py"),
        "spatial_head_sha256": digest(resources / "engine" / "spatial" / "head.npz"),
    }
    if args.archive:
        report["disk"]["archive_bytes"] = args.archive.stat().st_size
        report["archive_sha256"] = digest(args.archive)
    desktop = measure(binary, "gui-benchmark", options)
    tui = measure(binary, "tui", options)
    scans = desktop["gui"]["scans"]
    ids = {s["inference"]["scan_id"] for s in scans}
    if len(ids | {tui["scan_id"]}) != 3:
        raise RuntimeError("Scan identifiers were reused")
    report["summary"] = {
        "gui_peak_mib": round(desktop["peak_combined_rss_kib"] / 1024, 1),
        "tui_peak_mib": round(tui["peak_combined_rss_kib"] / 1024, 1),
        "gui_load_ms": desktop["gui"]["ready_ms"],
        "gui_scan_ms": [s["wall_ms"] for s in scans],
        "tui_with_load_ms": tui["wall_ms"],
    }
    body = json.dumps(dict(report, desktop=desktop, tui=tui), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(body + "\n", encoding="utf-8")
    else:
        print(body)


if __name__ == "__main__":
    main()
