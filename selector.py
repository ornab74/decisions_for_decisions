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
    if not re.fullmatch(r"\[action\](lexical|semantic|blend|review)\[/action\]", tag):
        raise ValueError("Unsupported selector action")
    return tag


class Selector(nn.Module):
    """Learn a per-scene mixture from class scores, entropy and disagreement."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 24), nn.GELU(), nn.Linear(24, 1), nn.Sigmoid()
        )

    def forward(self, a, b):
        p, q = a.detach().softmax(-1), b.detach().softmax(-1)

        def entropy(x):
            return -(x * x.clamp_min(1e-9).log()).sum(-1, keepdim=True)

        features = torch.cat(
            (p, q, entropy(p), entropy(q), (p - q).abs().sum(-1, keepdim=True)), dim=-1
        )
        return self.net(features)
