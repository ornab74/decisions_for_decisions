"""Interactive route inspector for local builds."""

import tkinter as tk

import customtkinter as ctk

from desktop import BG, COLORS, FONT, MINT, MUTED, button, label, panel
from route_lab import scan
from route_map import POLICIES
from route_world import EVENTS

ROUTES = (MINT, "#8ac1ff", "#e8aaeb")
TILES = (
    "#12242c",
    "#152d32",
    "#193337",
    "#1e393b",
    "#244041",
    "#2a4645",
    "#334c49",
    "#3d534b",
    "#125580",
    "#beb69b",
)


class RouteTab:
    def __init__(self, owner, tab):
        self.owner = owner
        self.result = None
        self.section = None
        a, b = panel(tab, 0), panel(tab, 1)

        def add(p, text, size=13, col=MUTED, bold=False, pad=(3, 3), **kw):
            widget = label(p, text, size, col, bold, **kw)
            widget.pack(fill="x", padx=22, pady=pad)
            return widget

        add(a, "A → B    /    Route lab", 22, "white", True, (17, 2))
        add(a, "Synthetic terrain   •   3 paths   •   2 Llama passes")
        self.entry = ctk.CTkEntry(
            a, height=39, placeholder_text="Destination    e.g. London, UK"
        )
        self.entry.pack(fill="x", padx=22, pady=(9, 5))
        self.entry.bind("<Return>", lambda _: self.submit())
        self.go = button(a, "Simulate three corridors", self.submit)
        self.go.pack(fill="x", padx=22, pady=4)
        self.status = add(
            a,
            "A is assumed unless ROAD_ORIGIN is set. No device location is read.",
            12,
            MUTED,
            pad=(6, 4),
            wraplength=421,
            justify="left",
        )
        self.view = ctk.CTkSegmentedButton(
            a,
            values=["Terrain", "Quantum walk", "Relay channel"],
            command=self.draw,
            selected_color="#216452",
        )
        self.view.pack(fill="x", padx=22, pady=4)
        self.view.set("Terrain")
        self.map = tk.Canvas(a, bg=BG, height=290, highlightthickness=0)
        self.map.pack(fill="both", expand=True, padx=22, pady=(4, 4))
        self.map.bind("<Configure>", self.draw)
        self.map.bind("<Button-1>", self.pick)
        self.caption = add(
            a,
            "Route-relative terrain • A left, B right • no street data",
            12,
            MUTED,
            pad=(3, 15),
        )
        add(b, "Simulated load", 22, "white", True, (17, 2))
        add(b, "0–100   /   Chance of sustained two-event load ≥ 0.75", 13)
        self.controls = ctk.CTkSegmentedButton(
            b, values=list(POLICIES), command=self.choose, selected_color="#216452"
        )
        self.controls.pack(fill="x", padx=22, pady=9)
        self.controls.set(POLICIES[0])
        self.score = add(b, "Awaiting destination", 24, "white", True)
        self.control = add(b, "No live traffic or collision estimate", 12, MUTED)
        self.where = add(b, "Peak intensity by event", 15, "white", True, (9, 2))
        self.events = tk.Canvas(b, height=148, bg=BG, highlightthickness=0)
        self.events.pack(fill="x", padx=22, pady=(3, 8))
        self.events.bind("<Configure>", self.draw)
        add(b, "Llama event pairs   /   strongest section", 14, MINT, True)
        self.rules = add(
            b,
            "Select a point on the path for its six event scores.",
            12,
            "white",
            justify="left",
        )
        self.diag = add(b, "", 12, MUTED, wraplength=420, justify="left")
        reset = ctk.CTkButton(
            b,
            text="Show route peaks",
            height=28,
            fg_color="#284358",
            command=lambda: self.choose(self.controls.get()),
        )
        reset.pack(anchor="w", padx=22, pady=5)

    def choose(self, _):
        self.section = None
        self.draw()

    def pick(self, event):
        if not self.result:
            return
        self.section = max(
            0, min(31, int(32 * (event.x - 16) / max(1, self.map.winfo_width() - 32)))
        )
        self.draw()

    def submit(self):
        if self.owner.busy:
            return
        query = self.entry.get().strip()
        if not query:
            self.status.configure(text="Enter a destination first.")
            return
        self.result = None
        self.section = None
        self.entry.configure(state="disabled")
        self.status.configure(
            text="Building a world. CPU inference can take several minutes."
        )
        self.score.configure(text="Simulating…", text_color=MUTED)
        for obj in (self.rules, self.diag, self.control):
            obj.configure(text="")
        self.draw()

        def run():
            report = scan(self.owner.client, query, at=self.owner.simulation_time)
            if self.owner.receipts:
                from destination import save_receipt

                save_receipt(report, self.owner.receipts)
            return report

        def done(report):
            self.entry.configure(state="normal")
            self.owner.ready(report["inference"]["passes"][1]["backend"])
            self.show(report)

        def failed(err):
            self.entry.configure(state="normal")
            self.status.configure(text=str(err)[:130])
            self.score.configure(text="No result", text_color=COLORS["High"])

        self.owner.dispatch(run, done, failed)

    def show(self, report):
        self.result = report
        ctx = report["context"]
        a = ctx["path"][0]
        source = (
            "Assumed A"
            if ctx["origin_source"] == "ASSUMED-IMPOSSIBLE"
            else "Supplied A"
        )
        self.status.configure(
            text=f"{source}  {a[0]:.4f}, {a[1]:.4f}   →   {ctx['destination']}  /  {ctx['clock'][:16].replace('T', ' ')}"
        )
        self.choose(None)

    def draw(self, *_):
        if not hasattr(self, "events"):
            return
        m = self.map
        m.delete("all")
        self.events.delete("all")
        if not self.result:
            return
        w, h = m.winfo_width(), m.winfo_height()
        sx, sy = (w - 32) / 256, (h - 44) / 192
        for y, row in enumerate(self.result["terrain"]):
            for x, i in enumerate(row):
                m.create_rectangle(
                    16 + 4 * x * sx,
                    22 + 4 * y * sy,
                    16 + 4 * (x + 1) * sx + 1,
                    22 + 4 * (y + 1) * sy + 1,
                    fill=TILES[i],
                    outline="",
                )
        k = POLICIES.index(self.controls.get())
        r = self.result["routes"][k]
        for j in [i for i in range(3) if i != k] + [k]:
            path = self.result["routes"][j]
            pts = [
                (16 + sx * x, 22 + sy * y) for x, y in enumerate(path["terrain_rows"])
            ]
            m.create_line(
                *pts,
                fill=ROUTES[j],
                width=3 if j == k else 1,
                dash=() if j == k else (4, 3),
            )
        for x, name in ((16, "A"), (w - 16, "B")):
            m.create_oval(
                x - 10, h / 2 - 10, x + 10, h / 2 + 10, fill="white", outline=""
            )
            m.create_text(x, h / 2, text=name, fill=BG, font=(FONT, 10, "bold"))
        for i, name in enumerate(POLICIES):
            m.create_text(
                w * (i + 0.5) / 3,
                11,
                text=f"{name}  {self.result['routes'][i]['score']:.1f}",
                fill=ROUTES[i],
                font=(FONT, 10),
            )
        self.score.configure(
            text=f"{r['score']:.1f}   /   {r['band']}     ·     {r['km']:.1f} km",
            text_color=COLORS[r["band"]],
        )
        self.control.configure(
            text=f"No long links  {r['local_only']:.1f}     Classical  {r['classical_links']:.1f}     No selector  {r['no_selector']:.1f}"
        )
        values = r["event_peaks"]
        self.where.configure(text="Peak intensity by event")
        if self.section is not None:
            x = 8 * self.section + 4
            y = r["terrain_rows"][x]
            cx, cy = 16 + sx * x, 22 + sy * y
            m.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, outline="white", width=3)
            values = r["event_scores"][self.section]
            self.where.configure(
                text=f"Section {self.section + 1} of 32   /   event intensity"
            )
        c = self.events
        width = c.winfo_width()
        for i, (title, value) in enumerate(zip(EVENTS, values)):
            y = 14 + 24 * i
            c.create_text(9, y, text=title, fill="white", anchor="w", font=(FONT, 10))
            c.create_line(155, y, width - 53, y, width=6, fill="#254150")
            c.create_line(
                155, y, 155 + (width - 208) * value / 100, y, width=6, fill=ROUTES[k]
            )
            c.create_text(
                width - 8,
                y,
                text=f"{value:.1f}",
                anchor="e",
                fill=MINT,
                font=(FONT, 10),
            )
        self.plot(r, w, h)
        self.rules.configure(
            text="\n".join(
                f"{v['section']:02d}     {v['primary']} + {v['secondary']}    {v['score']:.1f}"
                for v in r["programs"]
            )
        )
        q = r["quantum"]
        self.diag.configure(
            text=f"48-draw estimate  {r['mc48']:.1f}    •    Peak-only selector  {r['peak_selector']:.1f}\n5-qubit walk   •   entropy {q['entropy_bits']:.2f} bits   •   purity {q['purity']:.3f}\nClick the path to inspect a section. No actual roads are observed."
        )

    def plot(self, r, w, h):
        panel = self.view.get()
        if panel == "Terrain":
            self.caption.configure(
                text="Route-relative terrain • A left, B right • no street data"
            )
            return
        m = self.map
        m.delete("all")
        ch = self.result["channel"]
        q = r["quantum"]
        if panel == "Quantum walk":
            a, b = [r[k]["probability"] for k in ("quantum", "feedback_quantum")]
            top = max(a + b)
            titles = ("Initial site probability", "After Llama feedback")
            note = f"Zone/site information   {q['zone_site_information_bits']:.3f} bits     •     Negativity   {q['negativity']:.3f}"
            footer = "5-qubit simulation   /   32 sites   /   shared vertical scale"
        else:
            a, b = ch["visibility"], [1 - v for v in ch["visibility"]]
            top = 1
            titles = ("Visibility", "Channel loss")
            note = f"{ch['active']} of {ch['relays']} relays active     •     Bell CHSH   {self.result['bell']['sampled']:.3f}"
            footer = (
                "Simulated 1 AU shell   /   3 energy bins   /   no physical telemetry"
            )
        dx = (w - 32) / 32
        for j, (series, title, color) in enumerate(
            zip((a, b), titles, (MINT, "#e8aaeb"), strict=True)
        ):
            start = 10 + j * (h - 40) / 2
            base = start + (h - 40) / 2 - 12
            m.create_text(
                16,
                start + 8,
                anchor="w",
                text=title,
                fill=color,
                font=(FONT, 10, "bold"),
            )
            m.create_text(
                w - 16,
                start + 8,
                anchor="e",
                text=f"Max {100 * max(series):.2f}%",
                fill="white",
            )
            for i, v in enumerate(series):
                x = 16 + i * dx
                m.create_rectangle(
                    x,
                    base,
                    x + dx - 2,
                    base - (base - start - 26) * v / top,
                    fill="white" if self.section == i else color,
                    outline="",
                )
        m.create_text(w / 2, h - 20, text=note, fill="white", font=(FONT, 10))
        self.caption.configure(text=footer)
