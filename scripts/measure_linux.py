"""Run an offline Linux desktop and terminal benchmark. Only Python's standard library."""

import argparse
import hashlib
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def disk(root):
    """Count each inode once. Include directories and symlinks, without following links."""
    inodes = set()
    file_bytes = allocated = 0
    for path in (root, *root.rglob("*")):
        stat = path.lstat()
        key = (stat.st_dev, stat.st_ino)
        if key in inodes:
            continue
        inodes.add(key)
        file_bytes += stat.st_size
        allocated += stat.st_blocks * 512
    return {
        "apparent_bytes": file_bytes,
        "allocated_bytes": allocated,
    }


def timeout(*_):
    raise TimeoutError("Benchmark failed to finish in 120 seconds")


def measure(executable, args, standard_input=""):
    with (
        tempfile.TemporaryDirectory() as home,
        tempfile.TemporaryFile() as src,
        tempfile.TemporaryFile() as out,
    ):
        src.write(standard_input.encode("utf-8"))
        src.seek(0)
        env = os.environ.copy()
        for name in tuple(env):
            if name.startswith(("ROAD_", "QRS_")):
                del env[name]
        if "XAUTHORITY" not in env and (Path.home() / ".Xauthority").exists():
            env["XAUTHORITY"] = str(Path.home() / ".Xauthority")
        env.update(
            HOME=home,
            XDG_CACHE_HOME=home + "/.cache",
            XDG_CONFIG_HOME=home + "/.config",
            XDG_DATA_HOME=home + "/.local/share",
        )
        start = time.monotonic_ns()
        env["ROAD_REVIEW_LAUNCH_NS"] = str(start)
        with subprocess.Popen(
            [str(executable), *args], cwd=home, env=env, stdin=src, stdout=out
        ) as process:
            signal.alarm(120)
            try:
                _, status, usage = os.wait4(process.pid, 0)
                process.returncode = os.waitstatus_to_exitcode(status)
            except TimeoutError:
                process.kill()
                raise
            finally:
                signal.alarm(0)
            if process.returncode != 0:
                raise RuntimeError(f"Failed on {args[0]}, exit {process.returncode}")
        result = {
            "wall_ms": round((time.monotonic_ns() - start) / 1e6, 2),
            "user_cpu_ms": round(usage.ru_utime * 1000, 2),
            "system_cpu_ms": round(usage.ru_stime * 1000, 2),
            "peak_rss_kib": usage.ru_maxrss,
            "major_faults": usage.ru_majflt,
            "home_allocated_bytes_after_exit": disk(Path(home))["allocated_bytes"],
        }
        out.seek(0)
        body = out.read().decode()
        if args[0] == "gui-benchmark":
            result["gui"] = json.loads(body)
            if len(result["gui"]["scans"]) != 6:
                raise ValueError("Incomplete GUI check")
        elif args[0] == "tui":
            if "28 scenarios" not in body:
                raise ValueError("TUI test failed")
        else:
            answer = json.loads(body)
            if (
                answer["scenario_count"] != 28
                or not answer["simulation_only"]
                or answer["weather"]["stations"]
            ):
                raise ValueError("Unexpected scan")
            result["label"] = answer["label"]
            result["simulation_ms"] = answer["elapsed_ms"]
        return result


def describe(values):
    vals = list(values)
    return {
        "min": min(vals),
        "median": round(statistics.median(vals), 3),
        "max": max(vals),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument(
        "--archive", type=Path, help="optional tar.gz corresponding to this executable"
    )
    p.add_argument("--repeats", type=int, default=3, choices=range(1, 21))
    args = p.parse_args()
    if sys.platform != "linux" or not os.getenv("DISPLAY"):
        p.error("Use a Linux desktop terminal with a Tk-compatible display.")
    signal.signal(signal.SIGALRM, timeout)
    binary = args.executable.resolve(strict=True)
    root = binary.parent
    if binary.name != "RoadReview" or not (root / "MANIFEST.sha256").is_file():
        p.error("Select the packaged executable in a complete extracted folder")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "MANIFEST.sha256"], cwd=root, check=True
    )
    cpu = next(
        (
            row.partition(":")[2].strip()
            for row in Path("/proc/cpuinfo").read_text().splitlines()
            if row.startswith("model name")
        ),
        "unknown",
    )
    limits = {}
    for name in ["cpu.max", "memory.max"]:
        limit = Path("/sys/fs/cgroup") / name
        if limit.is_file():
            limits[name] = limit.read_text().strip()
    report = {
        "task": "Offline Seattle, WA simulation. Six GUI scans, two scene checks, motion, model verification and session per launch. One scan each in the plain TUI, city CLI and coordinate CLI.",
        "environment": {
            "os": platform.freedesktop_os_release()["PRETTY_NAME"],
            "architecture": platform.machine(),
            "libc": platform.libc_ver(),
            "cpu": cpu,
            "logical_cpus_visible": len(os.sched_getaffinity(0)),
            "cgroup_v2": limits,
        },
        "disk": disk(root),
        "exe_sha256": digest(binary),
        "manifest_sha256": digest(root / "MANIFEST.sha256"),
        "repeats": args.repeats,
    }
    if args.archive:
        report["disk"]["archive_bytes"] = args.archive.stat().st_size
        report["archive_sha256"] = digest(args.archive)
    tests = {
        "desktop": (["gui-benchmark"], ""),
        "tui": (["tui", "--plain"], "Seattle, WA\n/grid\n/quit\n"),
        "city": (["destination", "Seattle, WA", "--json"], ""),
        "coordinates": (["destination", "47.6062, -122.3321", "--json"], ""),
    }
    summary = {}
    rows = {}
    for name, (args_for_test, text) in tests.items():
        runs = [measure(binary, args_for_test, text) for _ in range(args.repeats)]
        rows[name] = runs
        summary[name] = {
            metric: describe(r[metric] for r in runs)
            for metric in ("wall_ms", "peak_rss_kib")
        }
        summary[name]["cpu_ms"] = describe(
            round(r["user_cpu_ms"] + r["system_cpu_ms"], 2) for r in runs
        )
    gui = [r["gui"] for r in rows["desktop"]]
    summary["desktop"]["ready_ms"] = describe(r["ready_ms"] for r in gui)
    summary["desktop"]["ready_rss_kib"] = describe(r["ready"]["rss_kib"] for r in gui)
    summary["desktop"]["initial_scan_rss_kib"] = describe(
        r["scans"][0]["rss_kib"] for r in gui
    )
    for key in ("wall_ms", "simulation_ms"):
        summary["desktop"]["initial_scan_" + key] = describe(
            r["scans"][0][key] for r in gui
        )
        summary["desktop"]["warm_scan_" + key] = describe(
            s[key] for r in gui for s in r["scans"][1:]
        )
    print(json.dumps(dict(report, summary=summary, runs=rows), indent=2))


if __name__ == "__main__":
    main()
