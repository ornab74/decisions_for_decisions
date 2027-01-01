import json
from concurrent.futures import ThreadPoolExecutor

import customtkinter as ctk


def run(folder, base):
    from road import load

    ctk.set_appearance_mode("dark")
    app = ctk.CTk(fg_color="#101b25")
    app.title("Road review")
    app.geometry("600x610")
    app.minsize(560, 580)
    app.grid_columnconfigure(1, weight=1)
    app.grid_rowconfigure(2, weight=1)
    pool = ThreadPoolExecutor(1)
    model = pool.submit(load, folder, base)
    ctk.CTkLabel(app, text="Road scene review", font=("Arial", 27, "bold")).grid(
        row=0, columnspan=2, sticky="w", padx=30, pady=(24, 4)
    )
    source = json.loads((folder / "report.json").read_text())["source"]
    ctk.CTkLabel(
        app,
        text=f"{source.upper()} DATA    /    Research only    /    Human review required",
        text_color="#ffc983",
    ).grid(row=1, columnspan=2, sticky="w", padx=30)
    panel = ctk.CTkFrame(app, fg_color="#192a39")
    panel.grid(row=2, columnspan=2, padx=30, pady=16, sticky="nsew")
    panel.columnconfigure(1, weight=1)
    inputs = {}
    result = ctk.StringVar(value="Review the example or enter your own scene")
    for i, (name, value) in enumerate(
        [
            ("Road type", "urban"),
            ("Weather", "rain"),
            ("Traffic", "moderate"),
            ("Obstacles", "none"),
            ("Sensor notes", "none"),
            ("Vehicle type", ""),
        ]
    ):
        panel.rowconfigure(i, weight=1)
        ctk.CTkLabel(panel, text=name).grid(row=i, column=0, padx=18, sticky="w")
        var = ctk.StringVar(value=value)
        var.trace_add("write", lambda *_: result.set("Scene changed"))
        inputs[name.lower().replace(" ", "_")] = var
        ctk.CTkEntry(panel, textvariable=var, height=35).grid(
            row=i, column=1, padx=18, sticky="ew"
        )

    def submit():
        scene = {k: v.get() for k, v in inputs.items()}
        result.set("Checking scene…")
        button.configure(state="disabled")
        job = pool.submit(lambda: model.result()(scene))

        def poll():
            if not job.done():
                app.after(80, poll)
                return
            button.configure(state="normal")
            if scene != {k: v.get() for k, v in inputs.items()}:
                return
            try:
                response = job.result()
                result.set(
                    "Risk estimate   ·   " + (response["label"] or "Manual review")
                )
            except (ValueError, RuntimeError, OSError, KeyError) as exc:
                result.set(str(exc)[:105])

        poll()

    button = ctk.CTkButton(
        app,
        text="Assess scene",
        height=42,
        command=submit,
        fg_color="#09766f",
        hover_color="#095e5b",
    )
    button.grid(row=3, columnspan=2, padx=30, sticky="ew")
    ctk.CTkLabel(
        app, textvariable=result, font=("Arial", 16), wraplength=490, height=58
    ).grid(row=4, columnspan=2, pady=8)
    app.mainloop()
    pool.shutdown(wait=False, cancel_futures=True)
