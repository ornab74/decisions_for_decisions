"""Fast checks for attention equivalence, precision selection and model boundaries."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import llama
import scan_llama


class PrefixAttention(unittest.TestCase):
    def test_every_prefix_matches_independent_causal_attention(self):
        sequences = [[1, 2, 3, 8], [1, 2, 4], [1], [1, 2, 4, 7], [1, 2, 4], [9, 2, 4]]
        b = scan_llama.PrefixBatch(sequences, "cpu")
        generator = torch.Generator().manual_seed(2027)
        table = torch.randn(12, 16, generator=generator)
        names = ["attention_" + k for k in ("wq", "wk", "wv", "wo")] + [
            f"feed_forward_w{i}" for i in (1, 2, 3)
        ]
        weights = {k: torch.randn(16, 16, generator=generator) * 0.09 for k in names}
        weights.update(attention_norm=torch.ones(16), ffn_norm=torch.ones(16))
        block = llama.Block(weights, heads=4).requires_grad_(False)
        self.assertLess(len(b.ids), sum(map(len, sequences)))
        x = table[b.ids]
        reference = [table[sequence][None] for sequence in sequences]
        for _ in range(3):
            x = block.finish(x, b.attend(block, x))
            reference = [block(t) for t in reference]
            for i, seq in enumerate(sequences):
                torch.testing.assert_close(x[b.paths[i, : len(seq)]], reference[i][0])
                torch.testing.assert_close(x[b.last[i]], reference[i][0, -1])
                self.assertEqual(b.pool[i, :, len(seq) :].sum().item(), 0)

    def test_scan_does_not_retain_a_prefix_tree(self):
        a = scan_llama.PrefixBatch([[1, 2], [1, 3]], "cpu")
        b = scan_llama.PrefixBatch([[1, 3], [1, 2]], "cpu")
        self.assertEqual(a.ids.tolist(), [1, 2, 3])
        self.assertEqual(b.ids.tolist(), [1, 3, 2])

    def test_weight_identity_uses_matching_handle_metadata(self):
        from scan_llama import ScanBackbone

        base = ScanBackbone.__new__(ScanBackbone)
        with tempfile.TemporaryDirectory() as d:
            base.path = Path(d) / "model.bin"
            base.path.write_bytes(b"original")
            with base.path.open("rb") as first:
                base.identity = base.signature(os.fstat(first.fileno()))
            with patch.object(
                Path, "stat", side_effect=AssertionError("mixed file identities")
            ):
                base.check_file()
            other = Path(d) / "new.bin"
            other.write_bytes(b"modified")
            other.replace(base.path)
            with self.assertRaisesRegex(RuntimeError, "base changed"):
                base.check_file()

    def test_device_choices(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(scan_llama.select_device("auto"), "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA requested"):
                scan_llama.select_device("cuda")
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(scan_llama.select_device("cpu"), "cpu")
            self.assertEqual(scan_llama.select_device("auto"), "cuda")
        with self.assertRaises(ValueError):
            scan_llama.select_device("h200-replay")

    def test_forward_audit_counts_only_backbone_shapes(self):
        from scripts.audit_forward import ForwardTrace

        with ForwardTrace() as observed:
            x = torch.ones(1, 32, 1, 128)
            y = torch.nn.functional.scaled_dot_product_attention(x, x, x)
            # Use meta tensors to check shape accounting without allocating 172 MiB.
            a = torch.empty((16, 4096), device="meta")
            w = torch.empty((11008, 4096), device="meta")
            torch.nn.functional.linear(a, w)
            torch.nn.functional.linear(a, w[:12])
        self.assertEqual(observed.events, ["attention", "expand"])
        torch.testing.assert_close(x, y)

    def test_forward_audit_rejects_a_skipped_layer_or_wrong_projection(self):
        from scripts.audit_forward import BLOCK, ForwardTrace

        observed = ForwardTrace()
        observed.devices.add("cpu")
        observed.final = torch.ones(3, 3)
        observed.events = BLOCK * 31
        with self.assertRaisesRegex(RuntimeError, "operator trace"):
            observed.check(observed.final, "cpu")
        observed.events.extend(BLOCK)
        with self.assertRaisesRegex(RuntimeError, "projection"):
            observed.check(torch.zeros_like(observed.final), "cpu")
        with self.assertRaisesRegex(RuntimeError, "operator trace"):
            observed.check(observed.final, "cuda")
        observed.check(observed.final, "cpu")

    def test_dense_trained_projection_is_present(self):
        weights = torch.load("h200/model.pt", map_location="cpu", weights_only=True)
        self.assertEqual(sum(p.numel() for p in weights.values()), 18837072)
        projection = weights["base.blocks.31.w.attention_wo"]
        self.assertEqual(tuple(projection.shape), (4096, 4096))
        self.assertEqual(projection.dtype, torch.float32)
        for prefix in ("heads.0.", "heads.1.", "heads.2.", "heads.3.", "selector."):
            self.assertTrue(any(key.startswith(prefix) for key in weights))
