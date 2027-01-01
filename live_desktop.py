"""Live CustomTkinter road-scene workbench. All network I/O runs off the Tk thread."""

import json
import queue
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from desktop import (
    BG,
    COLORS,
    FONT,
    MINT,
    MUTED,
    PANEL,
    button,
    label,
    panel,
    vision_tab,
)
from live_client import FIELDS, LABELS, SOURCES, decode, unpack

RAIL = "#243c4d"
INK = "#10202d"
SOFT = "#83c3ff"
GOLD = COLORS["Medium"]
TITLES = ("Road type", "Weather and visibility", "Traffic", "Obstacles", "Pavement")
SAMPLES = {
    "Clear": ("urban", "clear", "low", "none", "dry road"),
    "Rain": ("urban", "rain", "moderate", "none", "wet road"),
    "Blocked lane": (
        "highway",
        "dense fog, less than 20 m visibility",
        "high",
        "blocked lane",
        "ice on pavement",
    ),
    "Incomplete": ("urban", "clear", "low", "none", "unknown"),
}
QUESTIONS = {
    "risk": "Overall risk",
    "conditions": "Surface and visibility",
    "conflict": "Traffic conflict",
}


def row(parent, padding=24, gap=0):
    f = ctk.CTkFrame(parent, fg_color="transparent", height=1)
    f.pack(fill="x", padx=padding, pady=gap)
    return f


def subtle(parent, text, command, width=110):
    return ctk.CTkButton(
        parent,
        text=text,
        command=command,
        font=(FONT, 13, "bold"),
        width=width,
        height=31,
        fg_color=RAIL,
        hover_color="#34566f",
        text_color="#edf5fa",
    )


def numbers(value):
    return (
        "<0.1%"
        if 0 < value < 0.001
        else ">99.9%"
        if 0.999 < value < 1
        else f"{value:.1%}"
    )


def scene_file(path):
    with Path(path).open("rb") as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError("Use one scene under 64 KiB")
    return unpack(decode(data))


class Console:
    def __init__(self, root, client, folder, *, at=None, coupling=0.85, receipts=None):
        self.simulation_time = at
        self.coupling = coupling
        self.receipts = receipts
        self.root, self.client = root, client
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.busy = False
        self.version = 0
        self.inputs = {}
        self.bars = {}
        self.records = []
        self.offline = getattr(self.client, "local", False)
        self.events = queue.SimpleQueue()
        if self.offline:
            self.client.progress = lambda *event: self.events.put(event)
        root.title(
            "Road review   /   Local Llama 2 7B"
            if self.offline
            else "Road review   /   Live inference"
        )
        root.geometry("1120x850")
        mark = Path(__file__).resolve().parent / "docs/road-review.png"
        if mark.is_file():
            self.icon = tk.PhotoImage(file=mark)
            root.iconphoto(True, self.icon)
        root.minsize(980, 810)
        head = row(root, 34, (22, 0))
        logo = tk.Canvas(head, width=45, height=45, bg=BG, highlightthickness=0)
        logo.pack(side="left", padx=(0, 13))
        logo.create_oval(1, 1, 43, 43, fill="#163b3f", outline="#27595b")
        for dx in (-1, 1):
            logo.create_line(22 + dx * 5, 10, 22 + dx * 12, 34, fill=MINT, width=2)
        logo.create_line(22, 10, 22, 36, fill="#effffb", width=2, dash=(4, 4))
        label(head, "Road review   /   3.0", 24, bold=True).pack(side="left")
        self.check = subtle(
            head,
            "Check models" if self.offline else "Check link",
            self.ping,
            112,
        )
        self.check.pack(side="right")
        self.link = label(head, "Connecting…", 14, MUTED, True)
        self.link.pack(side="right", padx=18)
        self.tabs = ctk.CTkTabview(
            root,
            fg_color=BG,
            anchor="nw",
            segmented_button_fg_color=PANEL,
            segmented_button_selected_color="#176456",
            segmented_button_selected_hover_color="#207b6b",
            segmented_button_unselected_color=PANEL,
            segmented_button_unselected_hover_color=RAIL,
        )
        self.tabs.pack(fill="both", expand=True, padx=20, pady=(0, 2))
        trip = self.tabs.add("Destination")
        self.route_lab = None
        if hasattr(client, "route_choices"):
            from route_tab import RouteTab

            route = self.tabs.add("Route lab")
            route.grid_columnconfigure((0, 1), weight=1, uniform="sides")
            route.grid_rowconfigure(0, weight=1)
            self.route_lab = RouteTab(self, route)
        scan = self.tabs.add("Scene lab")
        history = self.tabs.add("Session")
        spatial = self.tabs.add("Surface lattice")
        library = self.tabs.add("Models")
        for tab in (trip, scan, spatial, library):
            tab.grid_columnconfigure((0, 1), weight=1, uniform="sides")
            tab.grid_rowconfigure(0, weight=1)
        from destination_tab import Trip
        from model_tab import Models

        self.models = Models(self, library)
        self.trip = Trip(self, trip)
        self.build_output(panel(scan, 1))
        self.build_inputs(panel(scan, 0))
        self.build_history(history)
        self.tabs.configure(command=lambda: self.load_spatial(spatial, folder))
        self.spatial_ready = False
        footer = row(root, 34, (0, 10))
        label(
            footer,
            "Simulated training   ·   Human review required   ·   No vehicle control",
            12,
            GOLD,
        ).pack(side="left")
        self.digest = label(footer, "Awaiting verification", 12, MUTED)
        self.digest.pack(side="right")
        for key, value in zip(FIELDS, SAMPLES["Rain"], strict=True):
            self.inputs[key].set(value)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind(
            "<Control-Return>",
            lambda _event: (
                self.trip.submit()
                if self.tabs.get() == "Destination"
                else self.route_lab.submit()
                if self.tabs.get() == "Route lab"
                else self.submit()
                if self.tabs.get() == "Scene lab"
                else None
            ),
        )
        root.after(120, self.ping)

    def load_spatial(self, tab, folder):
        if self.tabs.get() == "Surface lattice" and not self.spatial_ready:
            self.spatial_ready = True
            try:
                vision_tab(
                    tab, folder, portable=getattr(self.client, "spatial_engine", False)
                )
            except (ImportError, OSError, ValueError, RuntimeError):
                label(
                    tab,
                    "The local lattice demo needs Torch and verified vision weights. Live road review remains available.",
                    14,
                    GOLD,
                ).grid(row=1, column=0, columnspan=2)

    def build_inputs(self, parent):
        line = row(parent, gap=(19, 8))
        label(line, "Road observations", 20, bold=True).pack(side="left")
        subtle(line, "Import JSON", self.import_json).pack(side="right")
        self.source = tk.StringVar(value="Roadscanner")
        self.source.trace_add("write", self.clear)
        picker = ctk.CTkSegmentedButton(
            parent,
            variable=self.source,
            values=list(SOURCES),
            height=36,
            font=(FONT, 14, "bold"),
            fg_color=BG,
            selected_color="#19665b",
            selected_hover_color="#24796c",
            unselected_color=BG,
            unselected_hover_color=RAIL,
        )
        picker.pack(fill="x", padx=24, pady=(2, 11))
        label(parent, "Example scenes", 13, MUTED).pack(fill="x", padx=24)
        examples = row(parent, gap=(1, 12))
        for i, name in enumerate(SAMPLES):
            examples.grid_columnconfigure(i, weight=1)
            subtle(examples, name, lambda n=name: self.set_example(n), 64).grid(
                row=0, column=i, padx=(0, 5 if i < 3 else 0), sticky="ew"
            )
        choices = json.loads(Path(__file__).with_name("live_choices.json").read_text())
        for key, title in zip(FIELDS, TITLES):
            label(parent, title, 13, MUTED).pack(fill="x", padx=24, pady=(4, 0))
            value = tk.StringVar()
            value.trace_add("write", self.clear)
            self.inputs[key] = value
            ctk.CTkComboBox(
                parent,
                values=choices[key],
                variable=value,
                height=36,
                font=(FONT, 14),
                fg_color=INK,
                border_width=1,
                border_color="#38546a",
                button_color=RAIL,
                button_hover_color="#38546a",
                dropdown_fg_color=PANEL,
                dropdown_hover_color=RAIL,
            ).pack(fill="x", padx=24)
        self.go = button(parent, "Run inference", self.submit)
        self.go.pack(fill="x", padx=24, pady=(21, 0))
        label(
            parent, "Only these five fields are sent. Leave out identifiers.", 12, MUTED
        ).pack(fill="x", padx=24, pady=(5, 8))

    def build_output(self, parent):
        top = row(parent, gap=(19, 0))
        label(top, "Assessment", 20, bold=True).pack(side="left")
        self.time = label(top, "", 12, MUTED)
        self.time.pack(side="right")
        self.title = label(parent, "", 34, MINT, True, height=50)
        self.title.pack(fill="x", padx=24, pady=(14, 0))
        self.note = label(
            parent, "", 13, MUTED, height=38, wraplength=386, justify="left"
        )
        self.note.pack(fill="x", padx=24, pady=(0, 8))
        for key, title in QUESTIONS.items():
            line = row(parent, gap=(11, 1))
            label(line, title, 15, bold=True).pack(side="left")
            choice = label(line, "", 14, bold=True)
            choice.pack(side="right")
            progress = ctk.CTkProgressBar(
                parent, height=8, fg_color=RAIL, progress_color=MINT
            )
            progress.pack(fill="x", padx=24, pady=(2, 2))
            detail = label(parent, "", 12, MUTED)
            detail.pack(fill="x", padx=24)
            self.bars[key] = choice, progress, detail
        label(parent, "Risk classifier weights", 15, bold=True).pack(
            fill="x", padx=24, pady=(18, 3)
        )
        self.stack = tk.Canvas(parent, height=10, bg=RAIL, highlightthickness=0)
        self.stack.pack(fill="x", padx=24)
        self.stack.bind("<Configure>", lambda _e: self.draw_weights())
        self.mix = label(parent, "", 13, MUTED, wraplength=390, justify="left")
        self.mix.pack(fill="x", padx=24, pady=(6, 0))
        self.route = label(parent, "", 13, SOFT, wraplength=395, justify="left")
        self.route.pack(fill="x", padx=24, pady=(13, 0))
        label(
            parent, "Scores describe model outputs, not crash probabilities.", 12, MUTED
        ).pack(side="bottom", fill="x", padx=24, pady=10)

    def build_history(self, tab):
        line = row(tab, 10, (12, 7))
        label(line, "Recent scene assessments", 19, bold=True).pack(side="left")
        subtle(line, "Clear session", self.reset_records).pack(side="right")
        label(
            tab,
            "The last 12 Scene lab requests stay in memory. Destinations are excluded. Select a scene to edit and run it again.",
            13,
            MUTED,
        ).pack(anchor="w", padx=10, pady=(0, 12))
        self.history = ctk.CTkScrollableFrame(tab, fg_color=BG)
        self.history.pack(fill="both", expand=True)
        self.reset_records()

    def reset_records(self):
        self.records.clear()
        self.redraw_records()

    def redraw_records(self):
        for w in self.history.winfo_children():
            w.destroy()
        if not self.records:
            label(
                self.history, "Run a Scene lab scan to add an assessment.", 14, MUTED
            ).pack(anchor="w", pady=35)
        for stamp, source, scene, result, elapsed in self.records:
            card = ctk.CTkFrame(self.history, fg_color=PANEL, corner_radius=12)
            card.pack(fill="x", pady=5)
            line = row(card, 16, (12, 3))
            label(
                line,
                f"{stamp}    {source}   /   {result['backend']['device']}",
                14,
                bold=True,
            ).pack(side="left")
            subtle(
                line, "Load scene", lambda s=source, x=scene: self.populate(s, x)
            ).pack(side="right")
            name = result["label"] or "Manual review"
            label(
                line,
                f"{name}    ·    {elapsed:.0f} ms",
                14,
                COLORS.get(name, GOLD),
                True,
            ).pack(side="right", padx=20)
            label(
                card,
                "   /   ".join(scene.values()),
                13,
                MUTED,
                wraplength=835,
                justify="left",
            ).pack(fill="x", padx=16, pady=(1, 12))

    def populate(self, source, scene):
        self.source.set(source)
        for k, v in scene.items():
            self.inputs[k].set(v)
        if self.tabs.get() != "Scene lab":
            self.tabs.set("Scene lab")

    def set_example(self, name):
        self.populate(self.source.get(), dict(zip(FIELDS, SAMPLES[name])))

    def import_json(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title="NAZA export or Roadscanner scene",
            filetypes=[("JSON scene", "*.json"), ("All files", "*")],
        )
        if not path:
            return
        try:
            self.populate(*scene_file(path))
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            messagebox.showerror(
                "Cannot import scene", str(exc)[:170], parent=self.root
            )

    def clear(self, *_):
        self.version += 1
        self.title.configure(text="Ready to scan", text_color="white")
        self.note.configure(
            text="Choose an example or edit the observations, then run inference.",
            text_color=MUTED,
        )
        self.time.configure(text="")
        self.route.configure(text="")
        self.mix.configure(text="")
        self.distribution = {}
        self.draw_weights()
        for choice, bar, detail in self.bars.values():
            choice.configure(text="")
            bar.set(0)
            detail.configure(text="")

    def draw_weights(self):
        self.stack.delete("all")
        x = 0
        for (_, v), color in zip(
            getattr(self, "distribution", {}).items(), (MINT, SOFT, "#b59ee9", GOLD)
        ):
            end = x + v * self.stack.winfo_width()
            self.stack.create_rectangle(x, 0, end, 10, fill=color, outline="")
            x = end

    def ready(self, info):
        if self.offline:
            self.link.configure(
                text=f"Local    ·    Llama 2 7B    /    {info['device']}",
                text_color=MINT,
            )
            self.digest.configure(
                text="SHA-256    "
                + info["base_sha256"][:12]
                + "   /   "
                + info["sha256"][:12]
            )
            self.models.ready(info)
            return
        mode = "Llama 2" if info["kind"] == "llama" else "Lexical"
        self.link.configure(
            text=f"Connected    ·    {info['device']}    /    {mode}", text_color=MINT
        )
        self.digest.configure(text=f"Verified checkpoint    {info['sha256'][:14]}")

    def dispatch(self, task, complete, on_error=None):
        self.busy = True
        self.check.configure(state="disabled")
        self.go.configure(state="disabled")
        self.trip.go.configure(state="disabled")
        if self.route_lab:
            self.route_lab.go.configure(state="disabled")
        for control in self.models.controls:
            control.configure(state="disabled")
        future = self.pool.submit(task)

        def finish():
            last = None
            while not self.events.empty():
                last = self.events.get_nowait()
            if last:
                self.models.update(*last)
                _stage, step, total = last
                if total == 32 and step:
                    self.link.configure(
                        text=f"Local    ·    Llama 2 7B    /    Layer {step} of 32",
                        text_color=MINT,
                    )
            if not future.done():
                self.root.after(25, finish)
                return
            self.busy = False
            for control in self.models.controls:
                control.configure(state="normal")
            self.go.configure(state="normal")
            self.trip.go.configure(state="normal")
            if self.route_lab:
                self.route_lab.go.configure(state="normal")
            self.check.configure(state="normal")
            try:
                result = future.result()
            except (
                OSError,
                ValueError,
                RuntimeError,
                TypeError,
                KeyError,
                ImportError,
            ) as err:
                if on_error:
                    if isinstance(err, (OSError, RuntimeError)):
                        self.link.configure(
                            text="Check Models" if self.offline else "Check connection",
                            text_color=GOLD,
                        )
                        self.digest.configure(text="Verification needed")
                    on_error(err)
                    return
                self.clear()
                self.link.configure(
                    text="Check Models" if self.offline else "Link unavailable",
                    text_color=COLORS["High"],
                )
                self.digest.configure(text="Verification needed")
                self.title.configure(text="No decision", text_color=GOLD)
                self.note.configure(text=str(err)[:140])
                return
            complete(result)

        finish()

    def ping(self):
        if not self.busy:
            self.link.configure(
                text="Verifying…" if self.offline else "Checking link…",
                text_color=MUTED,
            )

            def failed(error):
                self.models.failed(error)
                self.tabs.set("Models")

            self.dispatch(
                self.client.status, self.ready, failed if self.offline else None
            )

    def submit(self):
        if self.busy:
            return
        self.clear()
        revision = self.version
        scene = {k: v.get().strip() for k, v in self.inputs.items()}
        source = self.source.get()
        self.title.configure(text="Assessing…", text_color=SOFT)
        self.note.configure(
            text="Evaluating locally…"
            if self.offline
            else f"Waiting for the signed {source} response."
        )

        def call():
            start = time.perf_counter()
            result = self.client.predict(scene, source)
            return result, (time.perf_counter() - start) * 1000

        def display(pair):
            result, elapsed = pair
            self.ready(result["backend"])
            self.models.record(result)
            self.records.insert(
                0, (datetime.now().strftime("%H:%M:%S"), source, scene, result, elapsed)
            )
            del self.records[12:]
            self.redraw_records()
            if self.version != revision:
                return
            name = result["label"]
            self.time.configure(
                text=f"{result['inference_ms']:.0f} ms model    /    {elapsed:.0f} ms total"
            )
            self.title.configure(
                text=f"{name} risk" if name else "Manual review",
                text_color=COLORS.get(name, GOLD),
            )
            self.route.configure(text=source + "    ·    " + result["action"])
            if not name:
                self.note.configure(
                    text="Label withheld. "
                    + ", ".join(result["flags"]).replace("_", " ").capitalize()
                    + ".",
                    text_color=GOLD,
                )
                return
            self.note.configure(
                text="Review the observations before using this result."
            )
            for key, (choice, bar, detail) in self.bars.items():
                answer = result["answers"][key]
                win, scores = answer["choice"], answer["scores"]
                choice.configure(text=win, text_color=COLORS[win])
                bar.configure(progress_color=COLORS[win])
                bar.set(scores[win])
                detail.configure(
                    text="       ".join(f"{k}  {numbers(scores[k])}" for k in LABELS)
                )
            weights = result["answers"]["risk"]["weights"]
            self.distribution = {
                k: weights[k]
                for k in ("lexical", "context", "semantic", "fields")
                if k in weights
            }
            self.draw_weights()
            self.mix.configure(
                text="     ".join(
                    f"{k.capitalize()} {v:.0%}" for k, v in self.distribution.items()
                )
            )

        self.dispatch(call, display)

    def close(self):
        if self.offline:
            self.client.shutdown()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def open_live(
    client,
    folder,
    *,
    smoke=False,
    benchmark=False,
    at=None,
    coupling=0.85,
    receipts=None,
):
    ctk.set_appearance_mode("dark")
    ctk.DrawEngine.preferred_drawing_method = "polygon_shapes"
    root = ctk.CTk(fg_color=BG)
    width, height = root.winfo_screenwidth(), root.winfo_screenheight()
    scale = min(1.0, (width - 32) / 1120, (height - 85) / 850)
    if scale < 1:
        ctk.set_window_scaling(max(0.58, scale))
        ctk.set_widget_scaling(max(0.58, scale))
    ui = Console(root, client, folder, at=at, coupling=coupling, receipts=receipts)
    if smoke or benchmark:
        from gui_smoke import check_window

        finish = check_window(ui, folder, benchmark=benchmark)
    root.mainloop()
    if smoke or benchmark:
        finish()
