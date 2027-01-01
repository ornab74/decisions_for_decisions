"""City tokens and spatial message passing inside the pinned Llama transformer.

No scenario table or scalar risk calculation enters this module. The ordinary
scene path still uses causal text. Here each site is a continuous input token,
and half the heads in each layer exchange messages on the specified graph.
"""

import hashlib
import math

import torch
from torch.nn import functional as F

import grid_spec as spec
from llama import encode

# Low and high endpoints of each *physical input*, never targets or class labels.
ANCHORS = (("empty", "queue"), ("quiet", "busy"), ("dry", "ice"), ("clear", "fog"))


def token_signature(values):
    t = values.detach().cpu().float().contiguous().numpy().astype("<f4", copy=False)
    return hashlib.sha256(t.tobytes()).hexdigest()


def site_embeddings(base, values):
    def phrase(word):
        ids = encode(word, base.vocab)[1:]
        return base.embedding[ids].float().mean(0)

    anchors = torch.stack([phrase(w) for pair in ANCHORS for w in pair])
    scale = anchors.norm(dim=1).mean()
    weights = torch.stack((1 - values, values), -1).flatten(-2)
    x = weights @ anchors + phrase("road")
    return (scale * F.normalize(x, dim=-1)).to(base.dtype)


class GridBatch:
    """A causal prefix, followed by one grid or a pair of isolated grids."""

    def __init__(self, base, grids, paired):
        self.device = base.device
        self.prompts = [spec.prefix(g) for g in grids]
        self.ids = [encode(p, base.vocab) for p in self.prompts]
        self.branches = 2 if paired else 1
        self.offset = max(map(len, self.ids))
        n = self.offset + self.branches * spec.SITES
        if n > 512:
            raise ValueError("City context is too long")
        tokens = torch.tensor(
            [seq + [0] * (self.offset - len(seq)) for seq in self.ids],
            device=self.device,
        )
        values = torch.tensor(
            [g["cells"] for g in grids], device=self.device, dtype=torch.float32
        )
        site = site_embeddings(base, values)
        self.x = torch.cat(
            [F.embedding(tokens, base.embedding)] + [site] * self.branches, dim=1
        )
        self.mask, self.positions = self.geometry(grids, n)
        self.mask = self.mask.to(self.device)
        self.positions = self.positions.to(self.device)
        self.far = []
        self.centre_attention = []
        # In paired inference, SDPA must reduce over exactly the same column
        # positions in both arms. Even masked gaps can change reduction order.
        # Share the prefix projections, then batch equal-length key sequences.
        if paired:
            ids = torch.arange(n, device=self.device)
            self.indices = [
                torch.cat((ids[: self.offset], arm))
                for arm in ids[self.offset :].chunk(2)
            ]
            self.packed_mask = torch.cat(
                [self.mask.index_select(2, i).index_select(3, i) for i in self.indices]
            )

    def geometry(self, grids, n):
        # Heads 0..15 see the city prefix and their own site. Heads 16..31
        # see only permitted edges. Prefix rows can never read the grid.
        masks = torch.full((len(grids), 2, n, n), -torch.inf)
        coords = torch.arange(n).expand(len(grids), 2, -1).clone()
        xy = torch.tensor(spec.XY.T, dtype=torch.long) + 4
        causal = torch.zeros(self.offset, self.offset).masked_fill(
            torch.ones(self.offset, self.offset, dtype=torch.bool).triu(1), -torch.inf
        )
        for row, (g, tokens) in enumerate(zip(grids, self.ids, strict=True)):
            size = len(tokens)
            masks[row, :, : self.offset, :size] = causal[:, :size]
            for branch in range(self.branches):
                start = self.offset + spec.SITES * branch
                span = slice(start, start + spec.SITES)
                coords[row, :, span] = xy + size
                masks[row, 0, span, :size] = 0
                masks[row, 0, span, span].fill_diagonal_(0)
                strength = g["coupling"] if branch == 0 else 0.0
                masks[row, 1, span, span] = torch.tensor(spec.links(strength)).log()
        return masks, coords

    def attention(self, block, x, trace=False):
        batch, length, width = x.shape
        heads = block.heads
        size = width // heads
        half = heads // 2
        # Standard Llama rotary positions on the prefix. On the grid alternate
        # east and north coordinates across frequency pairs, in both arms.
        f = torch.arange(0, size, 2, device=x.device).float()
        pair = torch.arange(size // 2, device=x.device) % 2
        phase = self.positions[:, pair, :].transpose(1, 2) * (10000 ** (-f / size))
        co, si = phase.cos().to(x.dtype)[:, None], phase.sin().to(x.dtype)[:, None]
        z = F.rms_norm(x, (width,), block.w["attention_norm"], 1e-5)

        def project(key):
            t = (
                F.linear(z, block.w["attention_" + key])
                .view(batch, length, heads, size)
                .transpose(1, 2)
            )
            if key == "wv":
                return t
            a, b = t[..., ::2], t[..., 1::2]
            return torch.stack([a * co - b * si, b * co + a * si], dim=-1).flatten(-2)

        q, k, v = [project(key) for key in ("wq", "wk", "wv")]
        if self.branches == 2:
            q, k, v = [
                torch.cat([t.index_select(2, i) for i in self.indices])
                for t in (q, k, v)
            ]
            mask = self.packed_mask.to(x.dtype)
        else:
            mask = self.mask.to(x.dtype)
        groups = []
        for group in range(2):
            sl = slice(group * half, (group + 1) * half)
            groups.append(
                F.scaled_dot_product_attention(
                    q[:, sl], k[:, sl], v[:, sl], attn_mask=mask[:, group : group + 1]
                )
            )
        if trace:
            far = torch.tensor(spec.DIST[spec.CENTER] >= 3, device=x.device)
            center = self.offset + spec.CENTER
            region = slice(self.offset, self.offset + spec.SITES)
            z = (
                q[:, half:, center : center + 1].float()
                @ k[:, half:, region].float().transpose(-2, -1)
            ) / math.sqrt(size)
            z = z.squeeze(-2) + mask[:, 1, center, region][:, None, :].float()
            for mean in z.softmax(-1).mean(1).chunk(self.branches):
                self.far.append(mean[:, far].sum(-1).cpu().tolist())
                self.centre_attention.append(mean.cpu().tolist())
        out = torch.cat(groups, dim=1).transpose(1, 2)
        if self.branches == 2:
            first, second = out.chunk(2)
            out = torch.cat((first, second[:, self.offset :]), dim=1)
        return out.reshape(batch, length, width)


@torch.inference_mode()
def features(base, grids, *, paired=True, progress=None):
    """Run layers 0..30 and the restored H200 layer 31, including its output projection."""
    base.check_file()
    batch = GridBatch(base, grids, paired)
    x = batch.x
    del batch.x
    for i in range(31):
        block = base.blocks[str(i)] if base.resident else base.block(i)
        x = block.finish(x, batch.attention(block, x))
        del block
        if not base.resident:
            base.release_pages()
        if progress:
            progress("Llama 2 7B spatial attention", i + 1, 32)
    x = x.float()
    y = batch.attention(base.blocks["31"], x, trace=True)
    out = base.readout(x[:, batch.offset :], y[:, batch.offset :])
    out = out.reshape(len(grids), batch.branches, spec.SITES, -1)
    if not torch.isfinite(out).all():
        raise RuntimeError("Nonfinite spatial activations")
    base.check_file()
    return F.normalize(out, dim=-1), batch
