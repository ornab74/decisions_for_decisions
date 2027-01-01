"""Reader for the pinned Llama 2 7B GGJT v3 Q8_0 file. No executable model code."""

import hashlib
import itertools
import mmap
import struct
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SHA = "3bfdde943555c78294626a6ccd40184162d066d39774bd2c98dae24943d32cc3"
URL = "https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML/resolve/main/llama-2-7b-chat.ggmlv3.q8_0.bin"


def verify(f):
    f.seek(0)
    if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
        raise ValueError("Llama SHA256 mismatch")
    f.seek(0)


def fetch(path):
    path = Path(path)
    if path.exists():
        with path.open("rb") as f:
            verify(f)
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            with urllib.request.urlopen(URL, timeout=90) as response:
                while chunk := response.read(2**20):
                    out.write(chunk)
            out.flush()
            verify(out)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def index(buf):
    magic, version, vocab, width, _multiple, heads, depth, rotary, fmt = (
        struct.unpack_from("<9I", buf)
    )
    if (magic, version, vocab, width, heads, depth, rotary, fmt % 1000) != (
        0x67676A74,
        3,
        32000,
        4096,
        32,
        32,
        128,
        7,
    ):
        raise ValueError("Expected Llama 2 7B GGJT v3 Q8_0")
    pos = 36
    tokens, weights = {}, {}
    for i in range(vocab):
        (size,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        token = buf[pos : pos + size]
        (score,) = struct.unpack_from("<f", buf, pos + size)
        tokens[token] = (i, score)
        pos += size + 4
    while pos < len(buf):
        n, length, kind = struct.unpack_from("<3I", buf, pos)
        pos += 12
        dims = struct.unpack_from(f"<{n}I", buf, pos)[::-1]
        pos += 4 * n
        name = buf[pos : pos + length].decode()
        pos = (pos + length + 31) & ~31
        weights[name] = pos, dims, kind
        count = int(np.prod(dims))
        pos += {0: count * 4, 1: count * 2, 8: count // 32 * 34}[kind]
    if pos != len(buf):
        raise ValueError("Invalid tensor alignment")
    return tokens, weights


def encode(text, vocab):
    # Original llama.cpp score-based BPE with UTF-8 byte fallback.
    parts = [c.encode() for c in " " + text]
    while True:
        candidates = (
            (vocab[a + b][1], -i)
            for i, (a, b) in enumerate(itertools.pairwise(parts))
            if a + b in vocab
        )
        best = max(candidates, default=None)
        if best is None:
            break
        i = -best[1]
        parts[i : i + 2] = [parts[i] + parts[i + 1]]
    ids = [1]
    for p in parts:
        ids.extend([vocab[p][0]] if p in vocab else [b + 3 for b in p])
    if len(ids) > 512:
        raise ValueError("Scene exceeds 512 tokens. Review manually.")
    return ids


def tensor(buf, spec, device, dtype):
    pos, shape, kind = spec
    if kind == 8:
        blocks = (
            torch.frombuffer(
                buf, dtype=torch.int8, count=int(np.prod(shape)) // 32 * 34, offset=pos
            )
            .view(-1, 34)
            .to(device)
        )
        scales = blocks[:, :2].view(torch.float16)
        return (blocks[:, 2:].to(dtype) * scales.to(dtype)).reshape(shape)
    return (
        torch.frombuffer(
            buf,
            dtype={0: torch.float32, 1: torch.float16}[kind],
            count=int(np.prod(shape)),
            offset=pos,
        )
        .to(device, dtype, copy=True)
        .reshape(shape)
    )


class Block(nn.Module):
    def __init__(self, weights, heads=32):
        super().__init__()
        self.heads = heads
        self.w = nn.ParameterDict(weights)

    def forward(self, x):
        b, n, d = x.shape
        h = d // self.heads
        freq = 10000 ** (-torch.arange(0, h, 2, device=x.device).float() / h)
        phase = torch.outer(torch.arange(n, device=x.device), freq)
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)

        def rotate(t):
            a, c = t[..., ::2], t[..., 1::2]
            return torch.stack((a * cos - c * sin, c * cos + a * sin), -1).flatten(-2)

        z = F.rms_norm(x, (d,), self.w["attention_norm"], 1e-5)
        q, k, v = [
            F.linear(z, self.w["attention_" + key])
            .view(b, n, self.heads, h)
            .transpose(1, 2)
            for key in ("wq", "wk", "wv")
        ]
        y = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        x = x + F.linear(y.transpose(1, 2).reshape(b, n, d), self.w["attention_wo"])
        z = F.rms_norm(x, (d,), self.w["ffn_norm"], 1e-5)
        return x + F.linear(
            F.silu(F.linear(z, self.w["feed_forward_w1"]))
            * F.linear(z, self.w["feed_forward_w3"]),
            self.w["feed_forward_w2"],
        )


class Backbone(nn.Module):
    def __init__(self, path, device):
        super().__init__()
        if device != "cuda" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Use a BF16 CUDA GPU for Llama mode")
        with open(path, "rb") as f:
            verify(f)
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as buf:
                self.vocab, specs = index(buf)

                def load(key):
                    return tensor(buf, specs[key + ".weight"], device, torch.bfloat16)

                self.register_buffer(
                    "embedding", load("tok_embeddings"), persistent=False
                )
                self.register_buffer("norm", load("norm"), persistent=False)
                self.blocks = nn.ModuleList()
                for i in range(32):
                    prefix = f"layers.{i}."
                    weights = {
                        key[len(prefix) : -7].replace(".", "_"): load(key[:-7])
                        for key in specs
                        if key.startswith(prefix)
                    }
                    self.blocks.append(Block(weights).requires_grad_(False))
        self.blocks[-1].float().requires_grad_(True)

    def forward(self, texts):
        seqs = [encode(t, self.vocab) for t in texts]
        ids = torch.tensor(
            [s + [0] * (max(map(len, seqs)) - len(s)) for s in seqs], device="cuda"
        )
        x = F.embedding(ids, self.embedding)
        for block in self.blocks[:-1]:
            x = block(x)
        x = self.blocks[-1](x.float())
        last = x[range(len(seqs)), [len(s) - 1 for s in seqs]]
        return F.rms_norm(last, (4096,), self.norm.float(), 1e-5)
