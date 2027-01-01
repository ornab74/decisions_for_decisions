"""Verified weight downloads and model provenance in the desktop app."""

import queue
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from desktop import BG, COLORS, FONT, MINT, MUTED, button, label, panel
from weights import BUNDLES, FILES, fetch

PICKS = {
    "Portable desktop": "portable",
    "CPU checkpoint": "cpu",
    "Vision checkpoint": "vision",
    "Llama decision checkpoint": "decision",
    "All project weights and data": "release",
    "Llama 2 base only": "base",
    "Complete set including base": "all",
}
ROOT = Path(__file__).resolve().parent


def note(parent, text, color=MUTED, size=13):
    entry = label(parent, text, size, color, wraplength=380, justify="left")
    entry.pack(fill="x", padx=22, pady=(2, 6))
    return entry


class Models:
    def __init__(self, owner, tab):
        self.app = owner
        self.events = queue.SimpleQueue()
        self.future = None
        left, right = panel(tab, 0), panel(tab, 1)
        label(left, "Model library", 21, bold=True).pack(
            fill="x", padx=22, pady=(22, 8)
        )
        note(
            left,
            "The portable app includes everything for offline use. Choose a folder to export verified files or prepare a separate server.",
        )
        self.selection = ctk.StringVar(value="Portable desktop")
        self.menu = ctk.CTkOptionMenu(
            left,
            values=list(PICKS),
            variable=self.selection,
            command=self.describe,
            height=42,
            font=(FONT, 14, "bold"),
            fg_color="#284154",
            button_color="#305269",
            button_hover_color="#3b677e",
            dropdown_fg_color="#1c2e40",
        )
        self.menu.pack(fill="x", padx=22, pady=(10, 8))
        self.size = note(left, "", MINT, 14)
        self.description = note(left, "")
        self.get = button(left, "Choose folder and download", self.choose)
        self.get.pack(fill="x", padx=22, pady=(15, 10))
        self.verify = ctk.CTkButton(
            left,
            text="Verify a folder",
            command=lambda: self.choose(True),
            height=37,
            fg_color="#284154",
            hover_color="#355269",
            font=(FONT, 14, "bold"),
        )
        self.verify.pack(fill="x", padx=22)
        self.bar = ctk.CTkProgressBar(left, height=6, fg_color=BG, progress_color=MINT)
        self.bar.pack(fill="x", padx=22, pady=(20, 4))
        self.bar.set(0)
        self.current = note(
            left, "Ready. Existing files are checked and never overwritten."
        )
        self.describe(self.selection.get())
        label(right, "Seattle release", 21, bold=True).pack(
            fill="x", padx=22, pady=(22, 5)
        )
        note(right, "seattle-low-v1    /    Simulated training", MINT, 14)
        for title, key in [
            ("Destination ensemble", "flow/weights.npz"),
            ("H200 decision head", "h200/model.pt"),
            ("CPU and vision export", "portable/weights.npz"),
            ("H200 score table", "results/seattle.json"),
        ]:
            label(right, title, 14, bold=True).pack(fill="x", padx=22, pady=(8, 0))
            note(right, "SHA-256    " + FILES[key][1][:22] + "…")
        note(
            right,
            "The offline destination tab uses 28 saved H200 score rows. The scene and vision tabs run the trained CPU and raster weights. A signed service can evaluate new inputs remotely.",
        )
        note(
            right,
            "The destination model missed every High band in a winter pavement test. Do not use these simulations as driving guidance.",
            COLORS["Medium"],
        )
        ctk.CTkButton(
            right,
            text="Llama 2 terms and notice",
            height=32,
            fg_color="#284154",
            command=self.terms,
        ).pack(fill="x", padx=22, pady=(8, 10))

    def terms(self):
        w = ctk.CTkToplevel(self.app.root)
        w.title("Llama 2   /   License and acceptable use")
        w.geometry("690x520")
        area = ctk.CTkTextbox(w, wrap="word", font=(FONT, 14))
        area.pack(fill="both", expand=True, padx=15, pady=15)
        for element in ("Notice", "LICENSE", "USE_POLICY.md"):
            area.insert(
                "end", (ROOT / "h200" / element).read_text(encoding="utf-8") + "\n\n"
            )
        area.configure(state="disabled")
        w.after(120, w.focus_force)

    def describe(self, value):
        names = BUNDLES[PICKS[value]]
        size = sum(FILES[name][0] for name in names)
        self.size.configure(
            text=f"{len(names)} file{'s' if len(names) != 1 else ''}    /    {size / 1e6:,.2f} MB"
        )
        self.description.configure(
            text=(
                "Includes a separately licensed 7.16 GB Llama 2 base from Hugging Face. Read the terms first. The full model requires a compatible GPU."
                if "llama.bin" in names
                else "The trained projection and selector require the exact Llama 2 base on a BF16 CUDA node."
                if PICKS[value] == "decision"
                else "Files are fetched from a pinned GitHub commit and verified by length and SHA-256 before installation."
            )
        )

    def choose(self, check=False):
        if self.future is not None:
            return
        names = BUNDLES[PICKS[self.selection.get()]]
        if (
            not check
            and "llama.bin" in names
            and not messagebox.askokcancel(
                "Llama 2 download",
                "Review the Llama 2 license, notice and acceptable use policy before downloading. This requires at least 7.3 GB free. Continue?",
            )
        ):
            return
        dest = filedialog.askdirectory(title="Choose a model folder", mustexist=True)
        if not dest:
            return
        self.start(Path(dest), names, check)

    def start(self, dest, names, check):
        for control in (self.menu, self.get, self.verify):
            control.configure(state="disabled")
        self.bar.set(0)
        self.current.configure(text="Checking files…", text_color=MUTED)
        total = sum(FILES[name][0] for name in names)

        def work():
            done = 0
            for name in names:
                self.events.put((done / total, name))

                def progress(written, at=done, item=name):
                    self.events.put(((at + written) / total, item))

                fetch(name, dest / name, check=check, progress=progress)
                done += FILES[name][0]
            return len(names)

        self.future = self.app.pool.submit(work)
        self.tick()

    def tick(self):
        event = None
        while not self.events.empty():
            event = self.events.get_nowait()
        if event:
            frac, name = event
            self.bar.set(frac)
            self.current.configure(text=f"{frac:.1%}    /    {name}")
        if not self.future.done():
            self.app.root.after(130, self.tick)
            return
        try:
            count = self.future.result()
            self.bar.set(1)
            self.current.configure(
                text=f"Verified {count} of {count} files. All checksums match.",
                text_color=MINT,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            self.current.configure(
                text="Stopped. " + str(exc)[:165], text_color=COLORS["High"]
            )
        self.future = None
        for control in (self.menu, self.get, self.verify):
            control.configure(state="normal")
