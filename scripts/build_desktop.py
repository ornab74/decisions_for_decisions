"""Build only for the native OS. Windows and Linux builds use identical model pins."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import local_runtime
import weights

if sys.platform not in ("win32", "linux"):
    sys.exit("Only Linux and Windows are packaged for this release.")
for artifact in weights.BUNDLES["destination"]:
    weights.verify_file(artifact, ROOT / artifact)

options = [
    sys.executable,
    "-m",
    "PyInstaller",
    "--noconfirm",
    "--clean",
    "--onedir",
    "--name=RoadReview",
    "--console",
    "--noupx",
    "--log-level=WARN",
    "--collect-data=customtkinter",
    "--collect-data=tzdata",
    "--hidden-import=tkinter",
    "--hidden-import=tkinter.ttk",
    "--hidden-import=waitress",
    "--hidden-import=tkinter.messagebox",
    "--exclude-module=torch",
    "--exclude-module=cryptography",
    "--exclude-module=scipy",
    "--exclude-module=matplotlib",
    "--exclude-module=pytest",
    "--exclude-module=vision",
    "--exclude-module=road",
    "--exclude-module=lattice",
    "--exclude-module=historical_v1",
    "--exclude-module=flow_model",
    "--exclude-module=llama",
    "--exclude-module=selector",
    "--exclude-module=ipython",
    "--exclude-module=PIL.ImageQt",
    "--exclude-module=PyQt5",
    "--icon=docs/road-review.ico",
]
if os.name == "nt":
    options.append("--hide-console=hide-early")
else:
    for glob in ("libtcl*.so", "libtk*.so"):
        for lib in (Path(sys.base_prefix) / "lib").glob(glob):
            options.extend(["--add-binary", str(lib) + ":."])
for item in (
    *weights.BUNDLES["destination"],
    "portable/vision.npz",
    "routes/heads.npz",
    "routes/v2/threshold.npz",
    "live_choices.json",
    "scenes.txt",
    "examples/incomplete.json",
    "h200/Notice",
    "h200/USE_POLICY.md",
    "h200/LICENSE",
    "assets/README.md",
    "LICENSE",
    "docs/road-review.png",
):
    options.extend(["--add-data", item + ":" + str(Path(item).parent)])
options.extend(["--add-data", "spatial/head.npz:engine/spatial"])
for file in local_runtime.WORKER_FILES:
    options.extend(["--add-data", file + ":engine"])
for engine in ("cpu", "cuda"):
    options.extend(["--add-data", str(local_runtime.lockfile(engine)) + ":runtime"])
uv = Path(sys.executable).parent / ("uv.exe" if os.name == "nt" else "uv")
if not uv.is_file():
    import uv as installer

    uv = Path(installer.find_uv_bin())
options.extend(["--add-binary", str(uv) + ":runtime"])
subprocess.run([*options, "app.py"], check=True)
exe = (
    ROOT
    / "dist"
    / "RoadReview"
    / ("RoadReview.exe" if os.name == "nt" else "RoadReview")
)
subprocess.run([str(exe), "package-test"], check=True, cwd=exe.parent, timeout=120)
