"""Small real attention operations test both arms without downloading 7B weights."""

import unittest
from types import SimpleNamespace

import torch

import grid_llama
import grid_spec as spec
import llama


class PairedAttention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen = torch.Generator().manual_seed(71)
        cls.base = SimpleNamespace(
            device="cpu",
            dtype=torch.float32,
            embedding=torch.randn(259, 32, generator=gen),
            vocab={},
        )
        params = {
            "attention_" + k: torch.randn(32, 32, generator=gen) * 0.1
            for k in ("wq", "wk", "wv", "wo")
        }
        params.update(
            {
                "feed_forward_w" + str(k): torch.randn(32, 32, generator=gen) * 0.1
                for k in (1, 2, 3)
            }
        )
        params.update(attention_norm=torch.ones(32), ffn_norm=torch.ones(32))
        cls.block = llama.Block(params, heads=4).requires_grad_(False)
        cls.g = {
            "schema": spec.SCHEMA,
            "at": "2027-01-01T06:30+00:00",
            "lat": 51.50853,
            "lon": -0.12574,
            "name": "London, GB",
            "coupling": 0.85,
            "cells": [[0.3, 0.2, 0.4, 0.1] for _ in range(81)],
        }

    def test_far_only_stimulus_and_no_cross_talk(self):
        batch = grid_llama.GridBatch(self.base, [self.g], True)
        center = batch.offset + spec.CENTER
        control = center + 81
        y = batch.attention(self.block, batch.x, trace=True)
        self.assertGreater(batch.far[0][0], 0)
        self.assertEqual(batch.far[1][0], 0.0)
        first = batch.centre_attention[0][0]
        self.assertAlmostEqual(sum(first), 1.0, places=6)
        self.assertEqual(len(spec.strongest_far({"center_attention": first})), 4)
        self.assertEqual(
            spec.strongest_far({"center_attention": batch.centre_attention[1][0]}), []
        )
        changed = batch.x.clone()
        changed[0, batch.offset] += torch.arange(32)
        changed[0, batch.offset + 81] += torch.arange(32)
        z = batch.attention(self.block, changed)
        # Site 0 is outside the one-hop neighbourhood. First-layer response
        # is possible in the far arm and impossible through the other mask.
        self.assertGreater(float((z[0, center] - y[0, center]).norm()), 1e-6)
        torch.testing.assert_close(z[0, control], y[0, control], rtol=0, atol=0)
        torch.testing.assert_close(
            z[:, : batch.offset], y[:, : batch.offset], rtol=0, atol=0
        )
        changed = batch.x.clone()
        changed[:, batch.offset : batch.offset + 81] *= -1
        a, b = batch.x, changed
        for _ in range(3):
            a = self.block.finish(a, batch.attention(self.block, a))
            b = self.block.finish(b, batch.attention(self.block, b))
        torch.testing.assert_close(
            a[:, batch.offset + 81 :], b[:, batch.offset + 81 :], atol=0, rtol=0
        )
        torch.testing.assert_close(
            a[:, : batch.offset], b[:, : batch.offset], atol=0, rtol=0
        )

    def test_location_prefix_alone_changes_sites(self):
        second = dict(self.g, name="Berlin, DE", lat=52.52, lon=13.405)
        batch = grid_llama.GridBatch(self.base, [self.g, second], True)
        c = batch.offset + spec.CENTER
        torch.testing.assert_close(batch.x[0, c], batch.x[1, c])
        result = batch.attention(self.block, batch.x)
        self.assertGreater(float((result[0, c] - result[1, c]).norm()), 1e-5)

    def test_unpaired_training_and_paired_serving_match(self):
        single = grid_llama.GridBatch(self.base, [self.g], False)
        pair = grid_llama.GridBatch(
            self.base, [dict(self.g, name="Longer settlement name"), self.g], True
        )
        a, b = single.x, pair.x
        for _ in range(3):
            a = self.block.finish(a, single.attention(self.block, a))
            b = self.block.finish(b, pair.attention(self.block, b))
            torch.testing.assert_close(a[0, -81:], b[1, -162:-81], rtol=1e-5, atol=2e-6)
        # Causal text rows must be identical to the ordinary text branch.
        text = single.x[:, : single.offset]
        raw = single.attention(self.block, single.x)
        torch.testing.assert_close(
            raw[:, : single.offset], self.block.attend(text), rtol=1e-5, atol=2e-6
        )

    def test_zero_coupling_and_isolated_batch(self):
        batch = grid_llama.GridBatch(self.base, [dict(self.g, coupling=0.0)], True)
        output = batch.attention(self.block, batch.x, trace=True)
        self.assertEqual(batch.far, [[0.0], [0.0]])
        torch.testing.assert_close(output[:, -162:-81], output[:, -81:], rtol=0, atol=0)

    def test_ablation_keeps_city_pairs_and_signs(self):
        from scripts.evaluate_links import summarize

        target = torch.eye(3)
        strong = 2 * target
        weak = torch.zeros_like(target)
        ids = ["first", "second", "third"]
        score = summarize(torch.stack((strong, weak), 1), target, ids)
        self.assertEqual(score["centres"], 3)
        self.assertEqual(score["primary_dominant_matches"], 3)
        self.assertEqual(score["near_only_dominant_matches"], 1)
        self.assertEqual(score["changed_bands"], 2)
        self.assertEqual(score["direct_links_lower_loss_on"], 3)
        self.assertGreater(score["mean_ce_gain_near_minus_primary"], 0)
        tied = summarize(torch.stack((strong, strong), 1), target, ids)
        self.assertEqual(tied["mean_ce_gain_near_minus_primary"], 0.0)
        self.assertEqual(tied["mean_max_abs_probability_shift"], 0.0)
