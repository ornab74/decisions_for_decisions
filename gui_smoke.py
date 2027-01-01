"""Exercise GUI state and packaged asset lookup on a native desktop."""

import time
from pathlib import Path

from weights import BUNDLES


def check_window(ui, folder):
    status = []
    deadline = time.monotonic() + 70

    def verify():
        ui.trip.place.set("Seattle, WA")
        ui.trip.submit()
        yield
        if (
            not ui.trip.report
            or ui.trip.report["scenario_count"] != 28
            or not ui.trip.entry.winfo_ismapped()
        ):
            raise RuntimeError("Destination simulation did not complete")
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
        ui.tabs.set("Surface lattice")
        ui.load_spatial(ui.tabs.tab("Surface lattice"), folder)
        yield
        if (
            not ui.spatial_ready
            or len(ui.tabs.tab("Surface lattice").winfo_children()) < 2
        ):
            raise RuntimeError("Vision tab did not load")
        ui.tabs.set("Models")
        ui.models.start(Path(__file__).resolve().parent, BUNDLES["portable"], True)
        yield
        if not ui.models.current.cget("text").startswith("Verified"):
            raise RuntimeError("Verification panel failed")
        ui.tabs.set("Session")
        yield
        status.append(True)
        ui.close()

    steps = verify()

    def tick():
        try:
            if time.monotonic() > deadline:
                raise RuntimeError("Desktop smoke test timed out")
            if not ui.busy and ui.models.future is None:
                next(steps)
            ui.root.after(240, tick)
        except StopIteration:
            return
        except Exception as error:  # noqa: BLE001 - surface any Tk callback failure to CI
            status.append(error)
            ui.close()

    ui.root.after(650, tick)

    def finish():
        if status != [True]:
            raise RuntimeError(str(status or "GUI closed before completing"))
        print("Verified the destination, scene, vision, model library and session tabs")

    return finish
