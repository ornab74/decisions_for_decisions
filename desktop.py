"""CustomTkinter desktop for the screened simulation lab."""

import os
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import customtkinter as ctk

BG = "#0d161f"
PANEL = "#152431"
MUTED = "#a1b5c5"
MINT = "#6be6c2"
COLORS = {"Low": MINT, "Medium": "#ffcc77", "High": "#ff9185"}
FONT = "Segoe UI" if os.name == "nt" else "DejaVu Sans"


def label(parent, text, size=14, color="white", bold=False, **kwargs):
    return ctk.CTkLabel(
        parent,
        text=text,
        text_color=color,
        font=(FONT, size, "bold" if bold else "normal"),
        anchor="w",
        **kwargs,
    )


def button(frame, text, fn):
    return ctk.CTkButton(
        frame,
        text=text,
        command=fn,
        fg_color=MINT,
        hover_color="#56cea9",
        height=42,
        text_color=BG,
        font=(FONT, 14, "bold"),
    )


def panel(tab, column):
    frame = ctk.CTkFrame(tab, fg_color=PANEL, corner_radius=14)
    frame.grid(row=0, column=column, sticky="nsew", padx=(5, 9), pady=8)
    return frame


def vision_tab(tab, folder, *, portable=False):
    left, right = panel(tab, 0), panel(tab, 1)
    label(left, "Two-frame occupancy", 19, bold=True).pack(
        fill="x", padx=24, pady=(17, 0)
    )
    label(left, "12 × 16 cells   /   1 m per cell   /   1 s interval", 13, MUTED).pack(
        fill="x", padx=24, pady=(0, 10)
    )
    grid = tk.Canvas(left, width=384, height=288, bg=BG, highlightthickness=0)
    grid.pack()
    label(left, "Earlier position (ring)    Current position (solid)", 13, MINT).pack(
        fill="x", padx=24, pady=(12, 0)
    )
    label(left, "The shaded corridor spans columns 7 to 10.", 12, MUTED).pack(
        fill="x", padx=24
    )
    label(right, "Corridor occupancy in 2 seconds", 18, bold=True).pack(
        fill="x", padx=20, pady=(17, 3)
    )
    if portable:
        import local_engine as vision

        estimate = vision.raster
        pixels, targets = vision.trajectories()
    elif not (folder / "vision.pt").exists():
        label(right, "Train or download the vision checkpoint first.", 13, MUTED).pack()
        return
    else:
        import vision

        estimate = vision.load(folder)
        (pixels, targets) = vision.split_frames()[1]
    position = 0
    bars = {}
    for name in ("local", "nonlocal"):
        value = label(right, "", 16, MINT, bold=True)
        value.pack(fill="x", padx=20, pady=(14, 3))
        bar = ctk.CTkProgressBar(right, progress_color=MINT, fg_color=BG, height=8)
        bar.pack(fill="x", padx=20)
        bars[name] = (value, bar)
    observed = label(right, "", 14, bold=True)
    observed.pack(fill="x", padx=20, pady=(24, 3))
    label(right, "Counterfactual   /   ASSUMED-IMPOSSIBLE", 13, "#ffcc77", True).pack(
        fill="x", padx=20, pady=(20, 0)
    )
    label(
        right,
        "If the future branches randomly after the last frame, identical inputs give a 50% ceiling. A fictional oracle reads the future branch. It is excluded from model scores.",
        13,
        MUTED,
        wraplength=355,
        justify="left",
    ).pack(fill="x", padx=20)

    def draw():
        nonlocal position
        frames = pixels[position]
        scores = estimate(frames)
        grid.delete("all")
        for r in range(vision.H):
            for c in range(vision.W):
                x, y = c * 24, r * 24
                grid.create_rectangle(
                    x,
                    y,
                    x + 23,
                    y + 23,
                    fill="#224958" if 6 <= c <= 9 else "#1a303f",
                    outline=BG,
                )
        points = [
            (int(i % 16) * 24 + 12, int(i // 16) * 24 + 12)
            for i in frames.reshape(2, -1).argmax(1)
        ]
        grid.create_line(*points[0], *points[1], fill=MINT, width=2)
        for j, (x, y) in enumerate(points):
            grid.create_oval(
                x - 8,
                y - 8,
                x + 8,
                y + 8,
                outline=MINT,
                fill=MINT if j else BG,
                width=2,
            )
        for name, (title, bar) in bars.items():
            title.configure(
                text=f"{name.capitalize()} attention score    {scores[name]:.1%}"
                if name == "nonlocal"
                else f"Local convolution score    {scores[name]:.1%}"
            )
            bar.set(scores[name])
        observed.configure(
            text=f"Scene {position + 1}   ·   Simulated outcome   {'Inside' if targets[position] else 'Outside'}"
        )
        position = (position + 1) % len(targets)

    button(left, "Next held-out trajectory", draw).pack(fill="x", padx=23, pady=14)
    draw()


def run(folder, base, client=None):
    if client is not None:
        from live_desktop import open_live

        return open_live(client, folder)

    from road import load
    from simulate import ALT, FLOW, GROUND, LABELS, OBJECT, QUESTIONS, ROAD, SKY

    folder = Path(folder)
    ctk.set_appearance_mode("dark")
    ctk.DrawEngine.preferred_drawing_method = "polygon_shapes"
    app = ctk.CTk(fg_color=BG)
    app.title("Road review  /  Decisions")
    app.geometry("1010x764")
    app.minsize(970, 740)
    pool = ThreadPoolExecutor(1)
    model = pool.submit(load, folder, base)
    label(app, "Road review", 27, bold=True).pack(anchor="w", padx=32, pady=(21, 0))
    mode = "Llama 2  /  Four experts" if base else "CPU  /  Lexical classifier"
    label(
        app,
        "SIMULATED TRAINING     ·     " + mode + "     ·     Human review required",
        13,
        "#ffcc77",
    ).pack(anchor="w", padx=32, pady=(2, 4))
    tabs = ctk.CTkTabview(
        app, fg_color=BG, segmented_button_selected_color="#176456", anchor="nw"
    )
    tabs.pack(fill="both", expand=True, padx=20, pady=(0, 8))
    scene = tabs.add("Road scene")
    spatial = tabs.add("Surface lattice")
    for tab in (scene, spatial):
        tab.grid_columnconfigure((0, 1), weight=1, uniform="equal")
        tab.grid_rowconfigure(0, weight=1)
    left, right = panel(scene, 0), panel(scene, 1)
    label(left, "Observations", 19, bold=True).pack(fill="x", padx=22, pady=(18, 6))
    title = label(right, "Ready to assess", 22, MINT, True)
    title.pack(fill="x", padx=22, pady=(18, 3))
    subtitle = label(
        right,
        "Scores are unverified outside the simulator.",
        13,
        MUTED,
        wraplength=365,
        justify="left",
    )
    subtitle.pack(fill="x", padx=22)
    bars = {}
    for q, name in zip(
        QUESTIONS, ["Overall risk", "Surface and visibility", "Traffic conflict"]
    ):
        line = label(right, name, 15, bold=True)
        line.pack(fill="x", padx=22, pady=(17, 3))
        bar = ctk.CTkProgressBar(right, fg_color=BG, progress_color=MINT, height=8)
        bar.pack(fill="x", padx=22, pady=(0, 3))
        detail = label(right, "", 12, MUTED)
        detail.pack(fill="x", padx=22)
        bars[q] = (name, line, bar, detail)
    weights = label(right, "", 13, MUTED, wraplength=360, justify="left")
    weights.pack(fill="x", padx=22, pady=(22, 0))
    inputs = {}

    def clear(*_):
        title.configure(text="Ready to assess", text_color=MINT)
        subtitle.configure(text="Scores are unverified outside the simulator.")
        weights.configure(text="")
        for name, line, bar, detail in bars.values():
            bar.set(0)
            detail.configure(text="")
            line.configure(text=name)

    for key, name, table, idx, default in [
        ("road_type", "Road type", ROAD, 4, "urban"),
        ("weather", "Weather", SKY, 0, "rain"),
        ("traffic", "Traffic", FLOW, 2, "moderate"),
        ("obstacles", "Obstacles", OBJECT, 3, "none"),
        ("sensor_notes", "Pavement", GROUND, 1, "wet road"),
    ]:
        label(left, name, 13, MUTED).pack(fill="x", padx=22, pady=(4, 0))
        v = ctk.StringVar(value=default)
        v.trace_add("write", clear)
        inputs[key] = v
        ctk.CTkComboBox(
            left,
            values=sorted(set(ALT[idx]) | {r[0] for r in table}),
            variable=v,
            height=35,
            font=(FONT, 13),
            fg_color=BG,
            border_color="#38546a",
        ).pack(fill="x", padx=22)

    def submit():
        payload = {k: v.get() for k, v in inputs.items()}
        clear()
        title.configure(text="Assessing…")
        go.configure(state="disabled")
        job = pool.submit(lambda: model.result()(payload))

        def poll():
            if not job.done():
                app.after(90, poll)
                return
            go.configure(state="normal")
            if payload != {k: v.get() for k, v in inputs.items()}:
                return
            try:
                response = job.result()
            except (ValueError, RuntimeError, OSError, KeyError) as e:
                title.configure(text="Manual review", text_color=COLORS["Medium"])
                subtitle.configure(text=str(e)[:116])
                return
            name = response["label"]
            title.configure(
                text=f"{name} risk" if name else "Manual review",
                text_color=COLORS.get(name, "#ffcc77"),
            )
            subtitle.configure(
                text=", ".join(response["flags"]) or "Derived from simulated scenarios"
            )
            if name is None:
                return
            for k, (heading, line, bar, detail) in bars.items():
                answer = response["answers"][k]
                choice = answer["choice"]
                scores = answer["scores"]
                line.configure(text=heading + "   ·   " + choice)
                bar.set(scores[choice])
                bar.configure(progress_color=COLORS[choice])
                detail.configure(
                    text="       ".join(f"{x} {scores[x]:.1%}" for x in LABELS)
                )
            w = response["answers"]["risk"]["weights"]
            weights.configure(
                text="Risk classifier weights\n"
                + "    ".join(f"{x.capitalize()} {v:.0%}" for x, v in w.items())
            )

        poll()

    go = button(left, "Assess scene", submit)
    go.pack(fill="x", padx=22, pady=(20, 12))
    clear()
    vision_tab(
        spatial,
        folder
        if (folder / "vision.pt").exists()
        else Path(__file__).resolve().parent / "h200",
    )
    label(
        app,
        "Research only. These scores do not establish safety or estimate crash probability.",
        12,
        MUTED,
    ).pack(pady=(0, 13))
    app.mainloop()
    pool.shutdown(wait=False, cancel_futures=True)
