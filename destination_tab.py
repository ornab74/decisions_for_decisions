"""One-field interface to the spatial Llama simulation."""

from __future__ import annotations

import math
import queue
import tkinter as tk
from datetime import UTC, datetime

import customtkinter as ctk

from desktop import BG, COLORS, FONT, MINT, MUTED, button, label, panel
from live_client import LABELS, SOURCES

RAIL = "#284154"
GOLD = COLORS["Medium"]


class Trip:
    def __init__(self, owner, tab):
        self.app = owner
        self.root = owner.root
        self.rev = 0
        self.report = None
        self.place = tk.StringVar()
        self.source = tk.StringVar(value="NAZA")
        self.weather = tk.BooleanVar(value=False)
        left, right = panel(tab, 0), panel(tab, 1)
        label(left, "Where are you going?", 22, bold=True).pack(
            fill="x", padx=24, pady=(21, 6)
        )
        label(left, "Destination", 14, MUTED).pack(fill="x", padx=24, pady=(10, 3))
        self.entry = ctk.CTkEntry(
            left,
            textvariable=self.place,
            placeholder_text="City, region or coordinates",
            height=46,
            font=(FONT, 17),
            fg_color=BG,
            border_color="#446379",
            border_width=1,
        )
        self.entry.pack(fill="x", padx=24)
        self.entry.bind("<Return>", lambda _e: self.submit())
        hints = ctk.CTkFrame(left, fg_color="transparent")
        hints.pack(fill="x", padx=24, pady=(8, 13))
        for i, name in enumerate(
            ("Seattle, WA", "London, UK", "Sydney, AU", "Tokyo, JP")
        ):
            hints.grid_columnconfigure(i, weight=1)
            ctk.CTkButton(
                hints,
                text=name,
                width=85,
                height=29,
                fg_color=RAIL,
                hover_color="#365775",
                text_color="#dfedf8",
                font=(FONT, 12),
                command=lambda s=name: self.place.set(s),
            ).grid(row=0, column=i, sticky="ew", padx=(0, 6 if i != 3 else 0))
        label(left, "Scanner", 14, MUTED).pack(fill="x", padx=24, pady=(5, 4))
        ctk.CTkSegmentedButton(
            left,
            values=list(SOURCES),
            variable=self.source,
            height=37,
            font=(FONT, 14, "bold"),
            fg_color=BG,
            selected_color="#19665b",
            selected_hover_color="#24796c",
            unselected_color=BG,
            unselected_hover_color=RAIL,
        ).pack(fill="x", padx=24)
        ctk.CTkCheckBox(
            left,
            text="Include nearby airport weather",
            variable=self.weather,
            font=(FONT, 14, "bold"),
            fg_color=MINT,
            checkmark_color=BG,
            border_color="#547087",
            checkbox_width=20,
            checkbox_height=20,
            hover_color="#32665f",
        ).pack(anchor="w", padx=24, pady=(22, 3))
        self.weather_note = label(
            left, "", 13, MUTED, wraplength=395, justify="left", height=44
        )
        self.weather_note.pack(fill="x", padx=24, pady=(1, 13))
        self.go = button(left, "Simulate destination", self.submit)
        self.go.pack(fill="x", padx=24)
        self.progress = ctk.CTkProgressBar(
            left, fg_color=RAIL, progress_color=MINT, height=4, corner_radius=1
        )
        self.progress.pack(fill="x", padx=24, pady=(13, 5))
        self.status = label(
            left, "", 13, MUTED, wraplength=390, justify="left", height=44
        )
        self.status.pack(fill="x", padx=24)
        warning = ctk.CTkFrame(left, fg_color="#10202d", corner_radius=12)
        warning.pack(fill="x", side="bottom", padx=24, pady=(4, 20))
        label(warning, "Actual road conditions   ·   Unknown", 14, GOLD, True).pack(
            fill="x", padx=16, pady=(10, 1)
        )
        label(
            warning,
            "No GPS, traffic or road sensor feed. Your starting point and route are unknown.",
            13,
            MUTED,
            wraplength=364,
            justify="left",
        ).pack(fill="x", padx=16, pady=(1, 13))
        top = ctk.CTkFrame(right, fg_color="transparent")
        top.pack(fill="x", padx=24, pady=(20, 0))
        label(top, "Simulated queue", 17, bold=True).pack(side="left")
        self.elapsed = label(top, "", 12, MUTED)
        self.elapsed.pack(side="right")
        self.band = label(right, "", 34, MINT, True, height=46)
        self.band.pack(fill="x", padx=24, pady=(5, 0))
        self.match = label(
            right, "", 13, MUTED, wraplength=390, justify="left", height=30
        )
        self.match.pack(fill="x", padx=24, pady=(0, 7))
        self.bars = {}
        for name in LABELS:
            f = ctk.CTkFrame(right, fg_color="transparent")
            f.pack(fill="x", padx=24, pady=2)
            label(f, name, 14, COLORS[name], True, width=70).pack(side="left")
            amount = label(f, "", 13, "white", True, width=64)
            amount.pack(side="right", padx=(12, 0))
            bar = ctk.CTkProgressBar(
                f, height=9, fg_color=RAIL, progress_color=COLORS[name]
            )
            bar.pack(fill="x", expand=True, side="left")
            self.bars[name] = (bar, amount)
        label(
            right,
            "Model scores   ·   Highest score sets the six-minute band.",
            12,
            MUTED,
        ).pack(fill="x", padx=24, pady=(1, 9))
        label(right, "Llama spatial attention", 16, bold=True).pack(
            fill="x", padx=24, pady=(4, 2)
        )
        view = ctk.CTkFrame(right, fg_color="transparent")
        view.pack(fill="x", padx=24, pady=(5, 3))
        self.canvas = tk.Canvas(
            view, width=220, height=220, bg=BG, highlightthickness=0
        )
        self.canvas.pack(side="left")
        self.details = label(view, "", 13, MUTED, wraplength=168, justify="left")
        self.details.pack(side="left", padx=(16, 0))
        self.caption = label(
            right, "", 12, MUTED, wraplength=398, justify="left", height=48
        )
        self.caption.pack(fill="x", padx=24, pady=(5, 6))
        for item in (self.place, self.source, self.weather):
            item.trace_add("write", self.clear)
        self.clear()

    def draw(self, view=None):
        grid = self.canvas
        grid.delete("all")
        coords = [
            (18 + 23 * col, 18 + 23 * row) for row in range(9) for col in range(9)
        ]
        for i, (x, y) in enumerate(coords):
            for j in (i + 1, i + 9):
                if j < 81 and not (i % 9 == 8 and j == i + 1):
                    grid.create_line(x, y, *coords[j], fill="#1e3c4b")
        if view:
            a = 40
            for b in view["strongest_far"]:
                x, y = coords[a]
                u, v = coords[b]
                grid.create_line(
                    x,
                    y,
                    (x + u) / 2 + 10,
                    (y + v) / 2 - 12,
                    u,
                    v,
                    smooth=True,
                    fill="#8fc8dd",
                    width=2,
                    dash=(3, 3),
                )
        peak = max(view["mass"]) if view else 1
        for i, (x, y) in enumerate(coords):
            radius = 2 if not view else 1.5 + 6.7 * math.sqrt(view["mass"][i] / peak)
            color = COLORS[view["cell_bands"][i]] if view else "#325262"
            grid.create_oval(
                x - radius, y - radius, x + radius, y + radius, fill=color, outline=""
            )
        grid.create_rectangle(101, 101, 119, 119, outline="#ffffff", width=2)

    def clear(self, *_):
        self.rev += 1
        self.report = None
        self.weather_note.configure(
            text="Downloads a global NOAA snapshot. The destination stays local."
            if self.weather.get()
            else "The local model uses the city, time and nearby settlements. No live traffic or road measurements."
        )
        self.band.configure(text="Awaiting destination", text_color="white")
        self.match.configure(text="Enter a city or decimal latitude, longitude.")
        self.elapsed.configure(text="")
        self.details.configure(
            text="9 × 9 cells\n1 km spacing\n\nTwo attention graphs\n\nWhite square\nDestination"
        )
        self.caption.configure(
            text="This grid represents hypothetical approaches. It is not a road map or a live location trace."
        )
        self.progress.set(0)
        self.status.configure(text=self.clock_note(), text_color=MUTED)
        for bar, value in self.bars.values():
            bar.set(0)
            value.configure(text="—")
        self.draw()

    def clock_note(self):
        stamp = self.app.simulation_time
        note = (
            (
                "Fixed time   ·   "
                + stamp.astimezone(UTC).strftime("%d %b %Y   %H:%M UTC")
            )
            if stamp
            else "Uses the current time at the destination."
        )
        if self.app.receipts:
            note += "   ·   Saving local JSON"
        return note

    def submit(self):
        if self.app.busy:
            return
        self.clear()
        version = self.rev
        place = self.place.get().strip()
        if not place:
            self.status.configure(
                text="Enter a city, region or coordinates first.", text_color=GOLD
            )
            self.entry.focus_set()
            return
        source = self.source.get()
        mode = "refresh" if self.weather.get() else "simulation"
        events = queue.SimpleQueue()
        self.band.configure(text="Simulating…", text_color=MINT)
        self.status.configure(text="Resolving the destination locally…")

        def run():
            from destination import via_client

            return via_client(
                self.app.client,
                place,
                source,
                weather=mode,
                now=self.app.simulation_time,
                coupling=self.app.coupling,
                progress=lambda n, total: events.put((n, total)),
            )

        def tick():
            if version != self.rev or not self.app.busy:
                return
            while not events.empty():
                n, total = events.get_nowait()
                self.progress.set(n / total)
                self.status.configure(
                    text=f"{source}   ·   Llama 2 7B   ·   Layer {n} of {total}"
                    if total == 32
                    else f"{source}   ·   Evaluated {n} of {total} scenarios"
                )
            self.root.after(60, tick)

        def fail(error):
            if version != self.rev:
                return
            self.clear()
            self.band.configure(text="No result", text_color=GOLD)
            self.status.configure(text=str(error)[:158], text_color=GOLD)

        def complete(report):
            self.app.ready(report["backend"])
            self.app.models.record(report)
            if version == self.rev:
                self.display(report)
                if self.app.receipts:
                    from destination import save_receipt

                    try:
                        save_receipt(report, self.app.receipts)
                    except OSError:
                        self.status.configure(
                            text="Scan complete. Could not save the receipt.",
                            text_color=GOLD,
                        )

        self.app.dispatch(run, complete, on_error=fail)
        tick()

    def display(self, report):
        self.report = report
        view = report["lattice"]
        wx = report["weather"]
        label_name = report["label"]
        self.band.configure(text=label_name, text_color=COLORS[label_name])
        clock = datetime.fromisoformat(view["local_time"])
        self.match.configure(
            text=f"{report['destination']['match']}   ·   {clock:%H:%M}   ·   {report['destination']['resolution']}"
        )
        ms = report["elapsed_ms"]
        duration = f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"
        suffix = (
            f"    /    Scan {report['inference']['scan_id'][:8]}"
            if report.get("inference")
            else ""
        )
        self.elapsed.configure(text=f"{report['source']}    /    {duration}{suffix}")
        self.progress.set(1)
        if wx["stations"]:
            st = wx["stations"][0]
            message = f"{len(wx['stations'])} airport report(s). Nearest {st['station']} at {st['km']:.1f} km, {st['age_min']:.0f} min old."
        elif wx["mode"] == "simulation":
            message = "81 simulated cells   ·   Weather off"
        else:
            message = f"{wx['status'].capitalize()}. Using synthetic priors."
        self.status.configure(text=f"{self.clock_note()}\n{message}")
        for name, (bar, val) in self.bars.items():
            p = view["nonlocal"]["scores"][name]
            bar.set(p)
            val.configure(text=f"{p:.1%}")
        run = report["inference"]
        self.details.configure(
            text=f"Nearby only   {view['local']['label']}\nAll links   {view['nonlocal']['label']}\n\nFar attention   {run['last_layer_far_attention']:.1%}\nMax shift   {100 * view['center_delta']:.2f} pts\n\nRaw scores SHA-256\n{report['model_scores_sha256'][:15]}…"
        )
        logits = report["model_logits"]["nonlocal"][report["center_index"]]
        self.caption.configure(
            text="Centre logits   "
            + "   /   ".join(f"{x:+.3f}" for x in logits)
            + "\nColour shows the band. Dashes show the strongest distant links."
        )
        self.draw(view)
