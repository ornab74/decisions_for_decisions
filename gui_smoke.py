"""Exercise real Tk widgets and packaged assets, optionally measuring one Linux GUI."""

import json
import os
import sys
import time
from pathlib import Path


def snapshot(client=None):
    """Linux reports KiB for the Vm* fields. Snapshot both local processes."""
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
    engine = {}
    if client and client.proc:
        with Path(f"/proc/{client.proc.pid}/status").open() as f:
            for row in f:
                k, _, v = row.partition(":")
                if k in ("VmRSS", "VmHWM", "VmSwap", "Threads"):
                    engine[k] = int(v.split()[0])
    return {
        "rss_kib": status["VmRSS"] + engine.get("VmRSS", 0),
        "gui_rss_kib": status["VmRSS"],
        "worker": engine,
        "peak_rss_kib": max(use.ru_maxrss, status["VmHWM"]),
        "swap_kib": status["VmSwap"],
        "threads": status["Threads"],
        "cpu_ms": round(1000 * (use.ru_utime + use.ru_stime), 2),
    }


def check_window(ui, folder, *, benchmark=False):
    status = []
    deadline = time.monotonic() + 3600
    records = {}
    if benchmark and sys.platform != "linux":
        raise ValueError("The resource benchmark needs Linux /proc.")

    def mark(name):
        if benchmark:
            ui.root.update_idletasks()
            records[name] = snapshot(ui.client)

    def verify():
        while not ui.client.info or not ui.trip.entry.winfo_ismapped():
            if ui.tabs.get() == "Models" and not ui.busy:
                raise RuntimeError(ui.models.current.cget("text"))
            yield
        if benchmark:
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
        ids, hidden, logits = set(), set(), set()
        for query, resolved in (
            ("Seattle, WA", "Seattle, WA, US"),
            ("London, UK", "London, GB"),
        ):
            ui.trip.place.set(query)
            started = time.perf_counter()
            ui.trip.submit()
            yield
            result = ui.trip.report
            if (
                not result
                or result["site_count"] != 81
                or result["weather"]["mode"] != "simulation"
                or result["backend"]["kind"] != "llama"
                or result["inference"]["layers"] != 32
                or result["inference"]["sites"] != 81
                or result["inference"]["prompts"] != 1
                or result["inference"]["branches"] != 2
                or result["inference"]["control_far_attention"] != 0
                or not result["inference"]["last_layer_far_attention"] > 0
                or not result["inference"]["center_hidden_l2_delta"] > 0
                or result["model_input"]["name"] != resolved
                or result["inference"]["scan_id"] in ids
                or result["inference"]["center_hidden_sha256"] in hidden
                or result["model_scores_sha256"] in logits
                or not ui.trip.entry.winfo_ismapped()
                or ui.trip.band.cget("text") != result["label"]
                or not result["simulation_only"]
            ):
                raise RuntimeError(
                    "Local destination failed. " + ui.trip.status.cget("text")
                )
            ids.add(result["inference"]["scan_id"])
            hidden.add(result["inference"]["center_hidden_sha256"])
            logits.add(result["model_scores_sha256"])
            print(
                "GUI local Llama scan", result["inference"], file=sys.stderr, flush=True
            )
            if benchmark:
                ui.root.update_idletasks()
                records["scans"].append(
                    {
                        "inference": result["inference"],
                        "wall_ms": round(1000 * (time.perf_counter() - started), 2),
                        "simulation_ms": result["elapsed_ms"],
                        "at_utc": result["query_time_utc"],
                        "label": result["label"],
                        "city": resolved,
                        "model_scores_sha256": result["model_scores_sha256"],
                        "shares": result["lattice"]["nonlocal"]["scores"],
                        "sites": result["site_count"],
                        **snapshot(ui.client),
                    }
                )
        ui.tabs.set("Scene lab")
        ui.set_example("Rain")
        ui.submit()
        yield
        if not ui.records or ui.records[0][3]["label"] != "Medium":
            raise RuntimeError("The Llama scene check failed. " + ui.note.cget("text"))
        if ui.records[0][3]["inference"]["scan_id"] in ids:
            raise RuntimeError("Scene reused a destination execution")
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
        ui.models.start(check=True, remember=False)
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
            if not ui.busy:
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
