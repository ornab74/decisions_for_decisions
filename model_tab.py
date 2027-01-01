"""Manage the active local Llama model and display per-scan evidence."""

from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from desktop import BG, COLORS, FONT, MINT, MUTED, button, label, panel
from weights import FILES

ROOT = Path(__file__).resolve().parent
SLATE = "#284154"
CHOICES = {"Auto": "auto", "CPU": "cpu", "NVIDIA GPU": "cuda"}


def note(parent, text, color=MUTED, size=13, *, gap=(3, 5)):
    entry = label(parent, text, size, color, wraplength=402, justify="left")
    entry.pack(fill="x", padx=24, pady=gap)
    return entry


def secondary(parent, text, fn):
    return ctk.CTkButton(
        parent,
        text=text,
        command=fn,
        height=34,
        fg_color=SLATE,
        hover_color="#355269",
        font=(FONT, 13, "bold"),
    )


class Models:
    def __init__(self, owner, tab):
        self.app = owner
        self.controls = []
        self.local = getattr(owner.client, "local", False)
        left, right = panel(tab, 0), panel(tab, 1)
        label(left, "Local inference", 21, bold=True).pack(
            fill="x", padx=24, pady=(20, 4)
        )
        note(left, "Llama 2 7B Chat    /    Q8_0    /    32 layers", MINT, 15)
        if self.local:
            self.local_panel(left)
        else:
            note(
                left,
                "This session uses the separately configured scanner service. Open the local app to manage a model on this computer.",
            )
        label(right, "Model details", 21, bold=True).pack(
            fill="x", padx=24, pady=(20, 2)
        )
        note(
            right,
            "Destinations use 81 cell states inside Llama and a trained queue classifier. Scene lab uses the original four experts.",
        )
        for title, key in [
            ("Llama 2 base  /  7.16 GB", "llama.bin"),
            ("Trained checkpoint  /  75.37 MB", "h200/model.pt"),
            ("Queue classifier  /  bundled", "spatial/head.npz"),
        ]:
            label(right, title, 14, bold=True).pack(fill="x", padx=24, pady=(5, 0))
            note(right, "SHA-256    " + FILES[key][1][:24] + "…", gap=(0, 1))
        label(right, "Latest scan", 16, bold=True).pack(fill="x", padx=24, pady=(12, 2))
        self.receipt = note(
            right, "Run a destination or scene to see execution details.", MINT
        )
        note(
            right,
            "Research only. The grid predicts simulated queue pressure. Real road safety is unvalidated. Do not use for driving guidance.",
            COLORS["Medium"],
            gap=(12, 9),
        )
        secondary(right, "Llama 2 license and acceptable use", self.terms).pack(
            fill="x", padx=24, pady=(5, 14)
        )

    def local_panel(self, left):
        client = self.app.client
        note(
            left,
            "Use the same weights on either device. CPU streams one layer at a time. GPU requires a compatible NVIDIA driver.",
            gap=(0, 9),
        )
        self.device = ctk.StringVar(
            value=next(k for k, v in CHOICES.items() if v == client.device)
        )
        devices = ctk.CTkSegmentedButton(
            left,
            values=list(CHOICES),
            variable=self.device,
            height=38,
            font=(FONT, 14, "bold"),
            fg_color=BG,
            selected_color="#176456",
            selected_hover_color="#207b6b",
            unselected_color=SLATE,
            unselected_hover_color="#355269",
            command=self.changed,
        )
        devices.pack(fill="x", padx=24, pady=(4, 12))
        label(left, "Weight folder", 14, bold=True).pack(fill="x", padx=24)
        self.path = ctk.StringVar(value=str(client.models))
        box = ctk.CTkEntry(
            left,
            textvariable=self.path,
            height=38,
            fg_color=BG,
            border_width=1,
            border_color=SLATE,
        )
        box.pack(fill="x", padx=24, pady=(4, 6))
        self.path.trace_add("write", self.changed)
        pick = secondary(left, "Choose another folder", self.choose)
        pick.pack(fill="x", padx=24)
        note(
            left,
            "Install downloads the local engine and 7.24 GB of model files. Existing weights are verified by SHA-256. Allow extra space for CUDA.",
            gap=(14, 8),
        )
        get = button(left, "Install and activate", self.download)
        get.pack(fill="x", padx=24, pady=(3, 7))
        verify = secondary(
            left, "Verify and use existing installation", lambda: self.start(check=True)
        )
        verify.pack(fill="x", padx=24)
        self.bar = ctk.CTkProgressBar(left, height=6, fg_color=BG, progress_color=MINT)
        self.bar.pack(fill="x", padx=24, pady=(16, 5))
        self.bar.set(0)
        self.current = note(
            left, "Choose a device and install, or verify an existing installation."
        )
        self.controls = [devices, box, pick, get, verify]

    def changed(self, *_):
        if self.local:
            self.bar.set(0)
            self.current.configure(
                text="Install or verify to activate this selection.", text_color=MUTED
            )

    def choose(self):
        folder = filedialog.askdirectory(
            title="Choose the folder for llama.bin and h200", parent=self.app.root
        )
        if folder:
            self.path.set(folder)

    def download(self):
        if messagebox.askokcancel(
            "Install Llama 2 7B",
            "Review the Llama 2 license and acceptable use policy before continuing. This downloads Python, PyTorch and missing model files. Allow 12 GB for CPU or 26 GB for NVIDIA GPU setup.",
            parent=self.app.root,
        ):
            self.start(check=False)

    def start(self, *, check, remember=True):
        if self.app.busy or not self.local:
            return
        if not self.path.get().strip():
            self.failed(ValueError("Choose a model folder first."))
            return
        client = self.app.client
        folder = Path(self.path.get().strip()).expanduser().absolute()
        device = CHOICES[self.device.get()]
        if folder != client.models or device != client.device:
            self.app.clear()
            self.app.trip.clear()
            self.receipt.configure(
                text="Run a destination or scene to see execution details."
            )
        self.app.link.configure(text="Preparing Llama 2…", text_color=MUTED)
        self.current.configure(text="Checking installation…", text_color=MUTED)
        self.bar.set(0)

        def load():
            client.configure(folder, device, remember=False)
            return client.setup(check=check, remember=remember)

        self.app.dispatch(load, self.app.ready, self.failed)

    def failed(self, error):
        self.app.link.configure(text="Setup required", text_color=COLORS["Medium"])
        self.app.digest.configure(text="No verified local model")
        if self.local:
            self.current.configure(
                text=(
                    "Choose Install and activate to prepare Llama 2 on this device."
                    if str(error).startswith("Missing ")
                    and not (self.app.client.models / "llama.bin").exists()
                    else str(error)[:172]
                ),
                text_color=COLORS["Medium"],
            )
            self.bar.set(0)

    def update(self, stage, done, total):
        if self.local:
            self.bar.set(done / total)
            extra = (
                f"{done / total:.0%}"
                if total > 1024
                else (f"{done}/{total}" if done else "")
            )
            self.current.configure(text=f"{stage}    {extra}", text_color=MUTED)

    def ready(self, info):
        if self.local:
            self.bar.set(1)
            self.current.configure(
                text=f"Verified   ·   {info['device']}   ·   PyTorch {info['torch']}",
                text_color=MINT,
            )

    def record(self, result):
        run = result.get("inference")
        if run:
            kind = (
                "81 cells × 2 grids" if "sites" in run else f"{run['prompts']} prompts"
            )
            self.receipt.configure(
                text=(
                    f"{run['device'].upper()}   /   {run['layers']} layers   /   {run['elapsed_ms'] / 1000:.1f} s\n"
                    f"{kind}   /   {run['input_tokens']:,} tokens   /   {run['dtype']}\n"
                    f"ID   {run['scan_id']}"
                )
            )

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
