"""One full forward pass for a set of local road decisions.

The only state shared by scans is model weights and the tokenizer. Prefixes
are shared within one forward pass, including their exact causal context.
"""

import mmap
import os
import warnings
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import llama


def select_device(requested):
    if requested not in ("auto", "cuda", "cpu"):
        raise ValueError("Device must be auto, cpu or cuda")
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if requested == "cuda":
        raise RuntimeError(
            "CUDA requested but unavailable. Install the NVIDIA runtime, "
            "check the driver and GPU, or select CPU."
        )
    return "cpu"


class PrefixBatch:
    """Index one invocation's prefix tree and map its nodes back to full prompts."""

    def __init__(self, sequences, device):
        nodes, paths, ids, positions, unique = {}, [], [], [], []
        longest = max(map(len, sequences))
        for row, sequence in enumerate(sequences):
            if not 1 <= len(sequence) <= 512:
                raise ValueError("Expected 1 to 512 tokens per prompt")
            path = []
            parent = -1
            for depth, token in enumerate(sequence):
                key = parent, token
                if key not in nodes:
                    nodes[key] = len(ids)
                    ids.append(token)
                    positions.append(depth)
                    unique.append(row * longest + depth)
                parent = nodes[key]
                path.append(parent)
            paths.append(path + [0] * (longest - len(path)))
        self.ids = torch.tensor(ids, device=device)
        self.positions = torch.tensor(positions, device=device)
        self.paths = torch.tensor(paths, device=device)
        self.unique = torch.tensor(unique, device=device)
        self.last = torch.tensor(
            [path[len(s) - 1] for s, path in zip(sequences, paths)], device=device
        )
        self.tokens = sum(map(len, sequences))
        lengths = torch.tensor(list(map(len, sequences)), device=device)[:, None]
        seq = torch.arange(longest, device=device)[None, :]
        parts = (seq * 8 // lengths).clamp(max=7)
        pool = F.one_hot(parts, 8).transpose(1, 2).float() * (seq < lengths).unsqueeze(
            1
        )
        self.pool = pool / pool.sum(-1, keepdim=True).clamp_min(1)

    def attend(self, block, x):
        # Expanding after the three projections makes each SDPA call ordinary
        # causal attention. No prompt can see another prompt's suffix or padding.
        d = x.size(-1)
        h = d // block.heads
        freq = 10000 ** (-torch.arange(0, h, 2, device=x.device).float() / h)
        phase = torch.outer(self.positions.float(), freq)
        cos = phase.cos().to(x.dtype)[:, None, :]
        sin = phase.sin().to(x.dtype)[:, None, :]
        z = F.rms_norm(x, (d,), block.w["attention_norm"], 1e-5)

        def projection(key):
            t = F.linear(z, block.w["attention_" + key]).view(-1, block.heads, h)
            if key != "wv":
                a, b = t[..., ::2], t[..., 1::2]
                t = torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)
            return t[self.paths].transpose(1, 2)

        y = F.scaled_dot_product_attention(
            projection("wq"), projection("wk"), projection("wv"), is_causal=True
        )
        return y.transpose(1, 2).reshape(-1, d)[self.unique]


class ScanBackbone(nn.Module):
    """Load the exact training base. Stream Q8 blocks on CPU and smaller GPUs."""

    def __init__(self, path, device, progress=None):
        super().__init__()
        self.device = device
        self.dtype = torch.bfloat16
        if device == "cuda" and not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            self.dtype = torch.float16
        if device == "cpu" and not fast_bf16():
            # Retain the training-time BF16 rounding of the base weights, but
            # allow SGEMM on hosts where BF16 matrix operations are emulated.
            self.dtype = torch.float32
        self.resident = (
            device == "cuda" and torch.cuda.mem_get_info()[0] >= 18 * 1024**3
        )
        self.path = Path(path)
        if progress:
            progress("Verifying Llama 2 7B SHA-256", 0, 32)
        with self.path.open("rb") as f:
            self.identity = self.signature(os.fstat(f.fileno()))
            llama.verify(f)
            self.buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.vocab, self.specs = llama.index(self.buf)
        self.register_buffer("embedding", self.load("tok_embeddings"), persistent=False)
        self.register_buffer("norm", self.load("norm"), persistent=False)
        self.blocks = nn.ModuleDict()
        if self.resident:
            for i in range(31):
                if progress:
                    progress("Loading Llama into GPU memory", i, 32)
                self.blocks[str(i)] = self.block(i)
        # The checkpoint replaces the ENTIRE FP32 output projection of layer 31.
        # Retain its training key base.blocks.31.w.attention_wo for strict restore.
        self.blocks["31"] = self.block(31).float()
        self.blocks["31"].w["attention_wo"].requires_grad_(True)
        self.release_pages()

    @staticmethod
    def signature(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def check_file(self):
        # Windows can expose different st_dev/st_ino representations through
        # stat(path) and fstat(fd). Compare two open handles on every platform.
        with self.path.open("rb") as current:
            identity = self.signature(os.fstat(current.fileno()))
        if identity != self.identity:
            raise RuntimeError(
                "The verified Llama base changed. Restart and verify the model."
            )

    def load(self, name):
        # tensor() always allocates the dequantized result or copies float tensors.
        # Nothing writes to the mapped view, even on Windows.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The given buffer is not writable"
            )
            return llama.tensor(
                self.buf, self.specs[name + ".weight"], self.device, torch.bfloat16
            ).to(self.dtype)

    def block(self, i):
        prefix = f"layers.{i}."
        weights = {
            key[len(prefix) : -7].replace(".", "_"): self.load(key[:-7])
            for key in self.specs
            if key.startswith(prefix)
        }
        return llama.Block(weights).requires_grad_(False)

    def release_pages(self):
        if hasattr(self.buf, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
            self.buf.madvise(mmap.MADV_DONTNEED)

    @torch.no_grad()
    def scan(self, sequences, progress=None):
        self.check_file()
        batch = PrefixBatch(sequences, self.device)
        x = F.embedding(batch.ids, self.embedding)
        tiles = []
        for i in range(31):
            block = self.blocks[str(i)] if self.resident else self.block(i)
            x = block.finish(x, batch.attend(block, x))
            if i in (7, 15, 23):
                tiles.append(batch.pool.to(x.dtype) @ x[batch.paths])
            del block
            if not self.resident:
                self.release_pages()
            if progress:
                progress("Llama 2 7B", i + 1, 32)
        attended = batch.attend(self.blocks["31"], x.float())[batch.last]
        self.check_file()
        stats = {
            "prompts": len(sequences),
            "input_tokens": batch.tokens,
            "prefix_nodes": len(batch.ids),
            "dtype": str(self.dtype).split(".")[-1],
            "storage": "resident" if self.resident else "streamed",
        }
        return x[batch.last].float(), attended, torch.cat(tiles, 1).bfloat16(), stats

    def readout(self, residual, attended):
        x = self.blocks["31"].finish(residual, attended)
        return F.rms_norm(x, (4096,), self.norm.float(), 1e-5)


def fast_bf16():
    capabilities = getattr(torch.cpu, "get_capabilities", dict)()
    return (
        capabilities.get("amx_bf16", False)
        or capabilities.get("avx512_bf16", False)
        or getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()
    )
