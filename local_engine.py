"""One local, persistent model worker. Every scan creates new prompt activations."""

from __future__ import annotations

import atexit
import secrets
import subprocess
import threading

import grid_spec
import local_runtime as runtime
from live_client import SOURCES, decode, encode, fields, require_backend, unpack
from weights import BUNDLES, FILES, fetch


def quiet(*_args):
    pass


class LocalClient:
    local = True
    spatial_engine = True

    def __init__(self, models=None, device=None, progress=quiet):
        self.models, self.device = runtime.settings(models, device)
        self.progress = progress
        self.gate = threading.RLock()
        self.stopped = threading.Event()
        self.proc = self.info = self.identity = None
        atexit.register(self.shutdown)

    def shutdown(self):
        """Stop an active scan and prevent another load after the window closes."""
        self.stopped.set()
        self.close()

    def emit(self, stage, done, total):
        if self.stopped.is_set():
            raise RuntimeError("Local session closed")
        self.progress(stage, done, total)

    def describe(self):
        return f"Llama 2 7B  /  {self.device.upper()}  /  {self.models}"

    def configure(self, models, device, *, remember=True):
        with self.gate:
            folder, device = runtime.settings(models, device)
            if folder != self.models or device != self.device:
                self.close()
            self.models, self.device = folder, device
            if remember:
                runtime.save(folder, device)

    def check_files(self):
        fingerprints = []
        for name in BUNDLES["inference"]:
            path = self.models / name
            if path.is_symlink():
                raise ValueError(f"Expected a regular weight file at {path}")
            if not path.is_file():
                raise RuntimeError(
                    f"Missing {name}. Choose Install and activate in Models, /download or setup."
                )
            st = path.stat()
            if st.st_size != FILES[name][0]:
                raise ValueError(f"{name} has the wrong size. Check the model folder.")
            fingerprints.append(
                (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            )
        return fingerprints

    def setup(self, *, check=False, remember=True):
        """Model files can live on another drive. Executables stay in the app data directory."""
        with self.gate:
            self.close()
            if not check:
                runtime.install(self.device, self.emit, self.stopped)
                for name in BUNDLES["inference"]:
                    path = self.models / name
                    if path.exists():
                        continue  # status() verifies the existing files in the worker.
                    total = FILES[name][0]
                    self.emit("Downloading " + name, 0, total)
                    fetch(
                        name,
                        path,
                        progress=lambda done, n=name, t=total: self.emit(n, done, t),
                    )
            info = self.status()
            if remember:
                runtime.save(self.models, self.device)
            return info

    def close(self):
        proc, self.proc = self.proc, None
        self.info = self.identity = None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            proc.stdin.close()
            proc.stdout.close()

    def receive(self, progress=None):
        proc = self.proc
        while proc is not None:
            line = proc.stdout.readline(1024 * 1024)
            if not line:
                self.close()
                raise RuntimeError(
                    "Inference worker stopped. Check available RAM, disk and runtime libraries."
                )
            message = decode(line)
            if "progress" in message:
                self.emit(*message["progress"])
                if progress:
                    progress(*message["progress"])
                continue
            if "error" in message:
                self.close()
                raise RuntimeError(message["error"])
            if "invalid" in message:
                raise ValueError(message["invalid"])
            return message
        raise RuntimeError("No model worker")

    def status(self):
        with self.gate:
            if self.stopped.is_set():
                raise RuntimeError("Local session closed")
            files = self.check_files()
            if self.info:
                if self.identity != files or self.proc.poll() is not None:
                    self.close()
                    raise RuntimeError(
                        "The model changed or stopped. Verify the files again."
                    )
                return self.info.copy()
            exe = runtime.runtime(self.device)
            script = runtime.ROOT / (
                "engine/worker.py" if runtime.FROZEN else "worker.py"
            )
            self.emit("Starting local PyTorch", 0, 32)
            self.proc = subprocess.Popen(
                [
                    str(exe),
                    "-I",
                    "-B",
                    "-u",
                    str(script),
                    str(self.models),
                    self.device,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                cwd=script.parent,
                **runtime.process_options(),
            )
            try:
                info = require_backend(self.receive()["backend"], "llama")
                if self.device != "auto" and self.device != info["engine"]:
                    raise RuntimeError(
                        "The verified engine did not match the requested device"
                    )
                if self.check_files() != files:
                    raise RuntimeError("Weights changed while loading")
                self.identity, self.info = files, info
                return info.copy()
            except BaseException:
                self.close()
                raise

    def _execute(self, payload, progress):
        """One request and one complete 32-layer progress trace on one worker."""
        with self.gate:
            info = self.status()
            request_id = secrets.token_hex(16)
            path = []

            def mark(stage, step, total):
                if total == 32 and step > 0:
                    path.append(step)
                if progress:
                    progress(step, total)

            try:
                self.proc.stdin.write(
                    encode({**payload, "request_id": request_id}) + b"\n"
                )
                self.proc.stdin.flush()
                message = self.receive(mark)
                if (
                    message.get("request_id") != request_id
                    or path != list(range(1, 33)) * (2 if "probe" in payload else 1)
                    or self.status() != info
                ):
                    raise RuntimeError("Incomplete local inference. No result issued.")
                if "probe" in payload:
                    from route_probe import check_probe

                    check_probe(message["probe"], payload["probe"], info["engine"])
                    return info, message
                if "route_prompts" in payload:
                    stats = message["inference"]
                    logits = message["logits"]
                    if (
                        stats["protocol"] != "route-choices-v1"
                        or stats["choices"] != "ABCDEF"
                        or stats["prompts"] != 4
                        or stats["prompt_sha256"]
                        != grid_spec.digest(payload["route_prompts"])
                        or stats["logits_sha256"] != grid_spec.digest(logits)
                        or len(logits) != 4
                        or any(
                            len(row) != 6
                            or any(not grid_spec.number(x, -1e6, 1e6) for x in row)
                            for row in logits
                        )
                    ):
                        raise RuntimeError("Invalid route inference")
                elif "grid" in payload:
                    grid_spec.require_result(message, payload["grid"])
                    stats = message["inference"]
                else:
                    results = message["results"]
                    if len(results) != len(payload["scenes"]):
                        raise RuntimeError(
                            "Incomplete local inference. No result issued."
                        )
                    stats = results[0]["inference"]
                    if stats["scenes"] != len(results) or any(
                        r["inference"] != stats for r in results
                    ):
                        raise RuntimeError("Inconsistent inference receipt")
                if (
                    stats["device"] != info["engine"]
                    or stats["layers"] != 32
                    or not stats["scan_id"]
                ):
                    raise RuntimeError("Inconsistent inference receipt")
            except (OSError, KeyError, RuntimeError, TypeError, IndexError):
                self.close()
                raise
            return info, message

    def route_probe(self, rows):
        info, message = self._execute({"probe": rows}, None)
        return {**message["probe"], "backend": info}

    def route_choices(self, prompts):
        info, message = self._execute({"route_prompts": prompts}, None)
        return {
            "inference": message["inference"],
            "logits": message["logits"],
            "backend": info,
        }

    def predict_grid(self, grid, source="NAZA", progress=None):
        if source not in SOURCES:
            raise ValueError("Unknown source")
        info, row = self._execute({"grid": grid_spec.validate(grid)}, progress)
        return {
            "inference": row["inference"],
            "logits": row["logits"],
            "backend": info,
            "source": source,
        }

    def predict_many(self, scenes, source="NAZA", progress=None):
        if source not in SOURCES or not 1 <= len(scenes) <= 28:
            raise ValueError("Invalid scanner or batch size")
        scenes = [fields(x) for x in scenes]
        info, message = self._execute({"scenes": scenes}, progress)
        return [
            dict(
                r,
                backend=info,
                source=source,
                schema="qrs-risk-v1",
                model="llama",
                inference_ms=r["inference"]["elapsed_ms"],
            )
            for r in message["results"]
        ]

    def predict(self, payload, source=None):
        detected, scene = unpack(payload)
        return self.predict_many([scene], source or detected)[0]

    def classify(self, scene):
        return self.predict(scene)
