"""Simulated circuit for training order and closed-set classifier actions."""

import re

import numpy as np
import torch
from torch import nn


def circuit(seed, shots=64):
    """Simulate Ry rotations and chained CNOTs on four qubits."""
    rng = np.random.default_rng(seed)
    psi = np.ones(1)
    for theta in rng.uniform(0.4, 2.7, 4):
        psi = np.kron(psi, [np.cos(theta / 2), np.sin(theta / 2)])
    ids = np.arange(16)
    for bit in range(3):
        psi = psi[ids ^ (((ids >> bit) & 1) << (bit + 1))]
    p = psi**2
    samples = rng.choice(16, size=shots, p=p)
    return samples, float(-np.sum(p * np.log2(p)))


def action(name):
    tag = f"[action]{name}[/action]"
    if not re.fullmatch(
        r"\[action\](lexical|semantic|context|blend|review)\[/action\]", tag
    ):
        raise ValueError("Unsupported selector action")
    return tag


class JointHead(nn.Module):
    """Three hidden states exchange evidence through self-attention."""

    def __init__(self, width, drop=0.12):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(width, 192), nn.GELU(), nn.Dropout(drop))
        self.norm = nn.LayerNorm(64)
        self.cross = nn.MultiheadAttention(64, 4, batch_first=True)
        self.project = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 3)
        )
        self.bias = nn.Parameter(torch.randn(3, 64) * 0.03)

    def forward(self, x):
        z = self.embed(x).view(-1, 3, 64) + self.bias
        h = self.norm(z)
        return self.project(z + self.cross(h, h, h, need_weights=False)[0])


class Selector(nn.Module):
    """A held-out router for each question, trained independently from the experts."""

    def __init__(self):
        super().__init__()
        self.route = nn.Sequential(nn.Linear(31, 40), nn.SiLU(), nn.Linear(40, 4))

    def forward(self, logits, novelty):
        # B x question x expert x class
        p = logits.softmax(-1)
        spread = p.topk(2, dim=-1).values
        entropy = -(p * p.clamp_min(1e-9).log()).sum(-1)
        distance = (p - p.mean(2, keepdim=True)).abs().sum(-1)
        identity = torch.eye(3, device=p.device).expand(len(p), -1, -1)
        features = torch.cat(
            (
                p.flatten(2),
                entropy,
                spread[..., 0] - spread[..., 1],
                distance,
                p.mean(2),
                identity,
                5 * novelty[:, None, None].expand(-1, 3, -1),
            ),
            dim=-1,
        )
        weights = self.route(features).softmax(-1)
        return (p * weights.unsqueeze(-1)).sum(2), weights


class Surface(nn.Module):
    """Local mixing plus global 2-D attention on depth x token-position tiles."""

    def __init__(self):
        super().__init__()
        self.tile = nn.Sequential(nn.LayerNorm(4096), nn.Linear(4096, 96), nn.GELU())
        self.position = nn.Parameter(0.02 * torch.randn(1, 24, 96))
        self.local = nn.Conv2d(96, 96, 3, padding=1, groups=96)
        self.norm = nn.LayerNorm(96)
        self.nonlocal_mix = nn.MultiheadAttention(96, 4, batch_first=True)
        self.questions = nn.Parameter(0.02 * torch.randn(1, 3, 96))
        self.readout = nn.MultiheadAttention(96, 4, batch_first=True)
        self.classify = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 3))

    def forward(self, tiles):
        z = self.tile(tiles.float()) + self.position
        local = self.local(z.transpose(1, 2).reshape(-1, 96, 3, 8))
        z = self.norm(z + local.flatten(2).transpose(1, 2))
        z = z + self.nonlocal_mix(z, z, z, need_weights=False)[0]
        q = self.questions.expand(len(z), -1, -1)
        return self.classify(q + self.readout(q, z, z, need_weights=False)[0])


class FieldHead(nn.Module):
    """Learn the interactions between 5 individually encoded observations."""

    def __init__(self):
        super().__init__()
        self.transform = nn.Sequential(
            nn.LayerNorm(4096),
            nn.Dropout(0.18),
            nn.Linear(4096, 64),
            nn.GELU(),
            nn.LayerNorm(64),
        )
        self.head = JointHead(320, 0.1)

    def forward(self, fields):
        return self.head(self.transform(fields.float()).flatten(1))
