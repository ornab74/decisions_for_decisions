"""Build only for the native OS. Windows and Linux builds use identical model pins."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import weights

if sys.platform not in ("win32", "linux"):
    sys.exit("Only Linux and Windows are packaged for this release.")
for artifact in weights.BUNDLES["portable"]:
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
    *weights.BUNDLES["portable"],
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
subprocess.run([*options, "app.py"], check=True)
exe = (
    ROOT
    / "dist"
    / "RoadReview"
    / ("RoadReview.exe" if os.name == "nt" else "RoadReview")
)
subprocess.run([str(exe), "self-test"], check=True, cwd=exe.parent, timeout=120)
