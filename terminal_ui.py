"""Keyboard-first, line-oriented interface for Linux and Windows terminals."""

import os
import shutil
import sys
import textwrap
from collections import deque
from pathlib import Path

from destination import save_receipt, via_client
from live_client import FIELDS, LABELS, SOURCES

TINT = {"Low": 42, "Medium": 221, "High": 210}
ACCENT = 79
MUTED = 110


def terminal_color():
    if (
        not sys.stdout.isatty()
        or os.getenv("TERM") == "dumb"
        or "NO_COLOR" in os.environ
    ):
        return False
    if os.name == "nt":
        import ctypes

        api = ctypes.windll.kernel32
        handle = api.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        if not api.GetConsoleMode(handle, ctypes.byref(mode)) or not api.SetConsoleMode(
            handle, mode.value | 4
        ):
            return False
    return True


class Terminal:
    def __init__(self, client, plain=False, *, at=None, coupling=0.85, receipts=None):
        self.at = at
        self.receipts = receipts
        self.coupling = coupling
        self.client = client
        self.plain = plain or not terminal_color()
        self.source = SOURCES[0]
        self.weather = "simulation"
        self.history = deque(maxlen=8)
        if getattr(self.client, "local", False):
            self.client.progress = self.progress

    def progress(self, stage, n, total):
        if total > 1024:
            if n not in (0, total) and n % (128 * 1024**2):
                return
            status = f"{n / total:.0%}"
        else:
            if n not in (0, total) and total == 32 and n % 4:
                return
            status = f"{n}/{total}" if n else ""
        print(self.tint(f"  {stage}  {status}", MUTED), flush=True)

    def receipt(self, result):
        if "inference" in result:
            run = result["inference"]
            self.note(
                f"Llama 2 7B  ·  {result['backend']['device']}  ·  {run['layers']} layers  ·  {run['input_tokens']:,} tokens"
            )
            self.note(f"Scan {run['scan_id']}  ·  {run['elapsed_ms'] / 1000:.1f} s")

    @property
    def width(self):
        return min(78, max(24, shutil.get_terminal_size((76, 25)).columns - 2))

    def tint(self, s, n=ACCENT):
        return s if self.plain else f"\033[38;5;{n}m{s}\033[0m"

    def note(self, s):
        print(textwrap.fill(s, width=self.width))

    def line(self):
        print(self.tint(("-" if self.plain else "─") * self.width, MUTED))

    def header(self):
        self.line()
        print(self.tint("  ROAD REVIEW") + "   /   " + self.source)
        if getattr(self.client, "local", False):
            self.note(self.client.describe())
            self.note(
                "First run  ·  /download installs Llama 2 and PyTorch. Use /models for details."
            )
        else:
            self.note("Signed service  ·  " + self.client.status()["device"])
        self.note(
            "Simulation only. Road conditions and your starting point are unknown."
        )
        self.line()
        if self.at:
            self.note(
                "Fixed simulation clock  ·  " + self.at.isoformat(timespec="minutes")
            )
        self.note("Enter a destination or /help. Try Seattle, WA or London, UK.")
        if hasattr(self.client, "route_probe"):
            self.note("Use /route London UK for three simulated A-to-B corridors.")

    def bars(self, score):
        n = max(5, min(46, self.width - 17))
        for k in LABELS:
            filled = round(n * score[k])
            bar = ("#" if self.plain else "█") * filled
            trail = ("." if self.plain else "░") * (n - filled)
            print(
                f"{k:6}  {self.tint(bar, TINT[k])}{self.tint(trail, 239)}  {score[k]:5.1%}"
            )

    def result(self, r):
        v = r["lattice"]
        weather = r["weather"]
        k = r["label"]
        self.line()
        print(self.tint("  " + k.upper() + "  ", TINT[k]) + " / SIMULATED")
        self.note(r["destination"]["match"] + "  ·  " + v["local_time"])
        self.note("Simulated queue pressure in six minutes")
        self.bars(v["nonlocal"]["scores"])
        self.receipt(r)
        z = r["model_logits"]["nonlocal"][r["center_index"]]
        self.note("Centre logits  ·  " + "  /  ".join(f"{x:+.4f}" for x in z))
        self.note(
            f"Nearby only {v['local']['label']}  ·  Long links {k}  ·  Max shift {100 * v['center_delta']:.2f} points"
        )
        self.note(
            f"81 cells  ·  Far attention {r['inference']['last_layer_far_attention']:.1%}  ·  Weather {weather['status']}  ·  {r['elapsed_ms'] / 1000:.2f} s"
        )
        self.note("Raw logits SHA-256  " + r["model_scores_sha256"])
        if self.receipts:
            try:
                path = save_receipt(r, self.receipts)
            except OSError:
                self.note("Scan complete. Could not save the receipt.")
            else:
                self.note(f"Saved local receipt  {path}")
        if weather["stations"]:
            wx = weather["stations"][0]
            self.note(
                f"Airport {wx['station']}  {wx['km']:.1f} km away  {wx['age_min']:.0f} min old"
            )
        self.note("Human review required. Never use for vehicle control.")
        self.line()
        self.history.appendleft(r)

    def grid(self):
        if not self.history:
            self.note("Simulate a destination first.")
            return
        view = self.history[0]["lattice"]
        self.note("Simulated bands   L low   M medium   H high   X destination")
        for row in range(9):
            marks = []
            for i in range(9 * row, 9 * row + 9):
                label = view["cell_bands"][i]
                symbol = "X" if i == 40 else label[0]
                marks.append(self.tint(symbol, TINT[label]))
            print("  " + " ".join(marks))
        self.note(
            f"Nearby only {view['local']['label']}   /   All links {view['nonlocal']['label']}"
        )

    def scene(self):
        self.note("Five fields, separated by |. Example")
        self.note("urban | rain | moderate | none | wet road")
        raw = input("Scene > ").strip()
        if not raw:
            return
        if raw.count("|") != 4:
            raise ValueError("Expected road | weather | traffic | obstacles | pavement")
        s = dict(zip(FIELDS, (v.strip() for v in raw.split("|")), strict=True))
        output = self.client.predict(s, self.source)
        self.receipt(output)
        if output["label"] is None:
            self.note("Manual review  ·  " + ", ".join(output["flags"]))
        else:
            self.note(
                "Scene band  ·  " + output["label"] + "  ·  human review required"
            )
            self.bars(output["answers"]["risk"]["scores"])

    def command(self, s):
        if s in ("/quit", "/q", "/exit"):
            return False
        if s in ("/help", "/?"):
            for title, desc in [
                ("Place", "city, region or lat, lon"),
                ("/models", "show folder, device and license location"),
                ("/download", "install verified weights and runtime"),
                ("/verify", "verify and load from disk"),
                ("/device", "choose auto, cpu or cuda"),
                ("/folder", "set local weights folder"),
                ("/scanner", "switch between NAZA and Roadscanner"),
                ("/scene", "review five observed fields"),
                ("/route", "compare simulated paths to a destination (local)"),
                ("/grid", "show the last 9 by 9 simulation"),
                ("/weather", "cycle off, cached and NOAA download"),
                ("/history", "last eight results in this session"),
                ("/clear", "forget local session history"),
                ("/quit", "leave the terminal"),
            ]:
                self.note(f"{title:10} {desc}")
        elif getattr(self.client, "local", False) and s == "/models":
            self.note(self.client.describe())
            self.note(
                "Needs 7.24 GB of weights plus the CPU or CUDA runtime. Review the Llama 2 license and use policy before /download."
            )
            self.note(str(Path(__file__).resolve().parent / "h200"))
            if self.client.info:
                self.note("Verified  ·  " + self.client.info["device"])
                self.note("Checkpoint  " + self.client.info["sha256"])
                self.note("Base  " + self.client.info["base_sha256"])
        elif getattr(self.client, "local", False) and s in ("/download", "/verify"):
            info = self.client.setup(check=s == "/verify")
            self.note("Verified local Llama 2 7B  ·  " + info["device"])
        elif getattr(self.client, "local", False) and s.partition(" ")[0] == "/device":
            mode = s.partition(" ")[2].strip().lower()
            if mode not in ("auto", "cpu", "cuda"):
                raise ValueError("Choose /device auto, /device cpu or /device cuda")
            self.client.configure(self.client.models, mode)
            self.note(self.client.describe())
        elif getattr(self.client, "local", False) and s.partition(" ")[0] == "/folder":
            folder = s.partition(" ")[2].strip().strip('"')
            if not folder:
                raise ValueError("Use /folder followed by a path")
            self.client.configure(Path(folder), self.client.device)
            self.note(self.client.describe())
        elif s.partition(" ")[0] == "/route":
            import route_v2 as route_lab

            query = s.partition(" ")[2].strip()
            if not query:
                raise ValueError("Enter /route followed by a destination")
            result = route_lab.scan(self.client, query, at=self.at)
            print(route_lab.summary(result))
            if self.receipts:
                self.note(str(save_receipt(result, self.receipts)))
        elif s == "/scanner":
            self.source = SOURCES[1 - SOURCES.index(self.source)]
            print(self.source)
        elif s == "/scene":
            self.scene()
        elif s == "/grid":
            self.grid()
        elif s == "/weather":
            self.weather = {
                "simulation": "cached",
                "cached": "refresh",
                "refresh": "simulation",
            }[self.weather]
            self.note(
                "Weather  ·  "
                + self.weather
                + (
                    "  ·  Queries NOAA's global feed on the next simulation."
                    if self.weather == "refresh"
                    else ""
                )
            )
        elif s == "/clear":
            self.history.clear()
            if not self.plain:
                print("\033[2J\033[H", end="")
            self.header()
        elif s == "/history":
            if not self.history:
                print("No saved results.")
            for r in self.history:
                self.note(
                    f"{r['label']:7} {r['destination']['match']}  ·  {r['lattice']['local_time']}"
                )
        elif s.startswith("/"):
            self.note("Unknown command. Use /help.")
        elif s:
            self.result(
                via_client(
                    self.client,
                    s,
                    self.source,
                    weather=self.weather,
                    now=self.at,
                    coupling=self.coupling,
                )
            )
        return True

    def run(self):
        self.header()
        while True:
            try:
                query = input(self.tint(f"{self.source} > ")).strip()
                if not self.command(query):
                    break
            except (KeyboardInterrupt, EOFError):
                print()
                break
            except (OSError, ValueError, RuntimeError) as e:
                self.note("No decision. " + str(e)[:160])
