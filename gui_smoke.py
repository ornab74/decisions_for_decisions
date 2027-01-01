"""Exercise real Tk widgets and packaged assets, optionally measuring one Linux GUI."""

import json
import os
import sys
import time
from pathlib import Path

from weights import BUNDLES


def snapshot():
    """Linux reports KiB for the Vm* fields. Record this application's PID only."""
    if sys.platform != "linux":
        raise ValueError("The resource benchmark needs Linux /proc.")
    import resource

    status = {}
    with Path("/proc/self/status").open() as f:
        for row in f:
            key, _, value = row.partition(":")
            if key in ("VmRSS", "VmHWM", "VmSwap", "Threads"):
                status[key] = int(value.split()[0])
    use = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "rss_kib": status["VmRSS"],
        "peak_rss_kib": max(use.ru_maxrss, status["VmHWM"]),
        "swap_kib": status["VmSwap"],
        "threads": status["Threads"],
        "cpu_ms": round(1000 * (use.ru_utime + use.ru_stime), 2),
    }


def check_window(ui, folder, *, benchmark=False):
    status = []
    deadline = time.monotonic() + 90
    records = {}
    if benchmark and sys.platform != "linux":
        raise ValueError("The resource benchmark needs Linux /proc.")

    def mark(name):
        if benchmark:
            ui.root.update_idletasks()
            records[name] = snapshot()

    def verify():
        if benchmark:
            while (
                not ui.link.cget("text").startswith("Offline")
                or not ui.trip.entry.winfo_ismapped()
            ):
                yield
            mark("ready")
            if "ROAD_REVIEW_LAUNCH_NS" in os.environ:
                elapsed = time.monotonic_ns() - int(os.environ["ROAD_REVIEW_LAUNCH_NS"])
                records["ready_ms"] = round(elapsed / 1e6, 2)
            records["display"] = [
                ui.root.winfo_screenwidth(),
                ui.root.winfo_screenheight(),
            ]
            records["window"] = [ui.root.winfo_width(), ui.root.winfo_height()]
            records["scans"] = []
        for _ in range(6 if benchmark else 1):
            ui.trip.place.set("Seattle, WA")
            started = time.perf_counter()
            ui.trip.submit()
            yield
            result = ui.trip.report
            if (
                not result
                or result["scenario_count"] != 28
                or result["weather"]["mode"] != "simulation"
                or result["backend"]["kind"] != "replay"
                or not ui.trip.entry.winfo_ismapped()
                or ui.trip.band.cget("text") != result["label"]
                or not result["simulation_only"]
            ):
                raise RuntimeError("Offline destination simulation did not complete")
            if benchmark:
                ui.root.update_idletasks()
                records["scans"].append(
                    {
                        "wall_ms": round(1000 * (time.perf_counter() - started), 2),
                        "simulation_ms": result["elapsed_ms"],
                        "at_utc": result["query_time_utc"],
                        "label": result["label"],
                        "shares": result["lattice"]["nonlocal"]["scores"],
                        "scenarios": result["scenario_count"],
                        **snapshot(),
                    }
                )
        ui.tabs.set("Scene lab")
        ui.set_example("Rain")
        ui.submit()
        yield
        if not ui.records or ui.records[0][3]["label"] != "Medium":
            raise RuntimeError("The CPU scene check failed")
        ui.set_example("Incomplete")
        ui.submit()
        yield
        if ui.title.cget("text") != "Manual review":
            raise RuntimeError("Missing input was accepted")
        mark("scenes")
        ui.tabs.set("Surface lattice")
        ui.load_spatial(ui.tabs.tab("Surface lattice"), folder)
        yield
        if (
            not ui.spatial_ready
            or len(ui.tabs.tab("Surface lattice").winfo_children()) < 2
        ):
            raise RuntimeError("Vision tab did not load")
        mark("motion")
        ui.tabs.set("Models")
        ui.models.start(Path(__file__).resolve().parent, BUNDLES["portable"], True)
        yield
        if not ui.models.current.cget("text").startswith("Verified"):
            raise RuntimeError("Verification panel failed")
        ui.tabs.set("Session")
        yield
        mark("all_tabs")
        status.append(True)
        ui.close()

    steps = verify()

    def tick():
        try:
            if time.monotonic() > deadline:
                raise RuntimeError("Desktop smoke test timed out")
            if not ui.busy and ui.models.future is None:
                next(steps)
            ui.root.after(10 if benchmark else 240, tick)
        except StopIteration:
            return
        except Exception as error:  # noqa: BLE001 - surface any Tk callback failure to CI
            status.append(error)
            ui.close()

    ui.root.after(10 if benchmark else 650, tick)

    def finish():
        if status != [True]:
            raise RuntimeError(str(status or "GUI closed before completing"))
        if benchmark:
            records["close"] = snapshot()
            print(json.dumps(records, allow_nan=False))
        else:
            print(
                "Verified the destination, scene, vision, model library and session tabs"
            )

    return finish
