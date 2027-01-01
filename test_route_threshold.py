"""Route v2 regression checks. No network, GPU or Llama weights required."""

import copy
import csv
import gzip
import hashlib
import json
import unittest
from datetime import datetime
from unittest.mock import patch

import numpy as np

import route_estimator as model
import route_v2 as lab
from grid_spec import digest
from route_features import distribution, summarize, wave
from route_probe import check_probe
from route_review import review
from route_world import burden, scenario
from scripts.evaluate_threshold import METRICS, OUT, PROTOCOL, evaluate


class RouteThreshold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.at = datetime.fromisoformat(PROTOCOL["clock"])
        cls.context = scenario(PROTOCOL["test"][0], at=cls.at)
        cls.inputs = lab.prepare(cls.context)["rows"]

    def test_sustained_pair(self):
        samples = np.random.default_rng(53).random((8, 48, 32, 6))
        m, w, e = summarize(samples)
        np.testing.assert_allclose(m, np.sort(burden(samples), axis=-1))
        np.testing.assert_allclose(
            distribution(m)[:, 0], (burden(samples) >= 0.75).mean(1)
        )
        self.assertEqual(w.shape, (8, 30, 4))
        self.assertEqual(e.shape, (8, 32, 6))
        samples.fill(0)
        samples[0, :, 4:7, 0:2] = 0.75
        self.assertEqual(distribution(summarize(samples)[0])[0, 0], 1)
        with self.assertRaises(ValueError):
            summarize(samples[:, :47])

    def test_expanded_probe(self):
        row = self.inputs[0]
        signal = [row[k] for k in ("base", "links", "vis", "prob")]
        before = wave(*signal)
        after = wave(*signal, np.pi * row["events"][:, 2])
        for q in [before, after]:
            self.assertEqual(q.shape, (32, 11))
            self.assertAlmostEqual(q[:, 0].sum(), 32)
            np.testing.assert_allclose(q[:, 0], q[:, 3:].mean(1))
            self.assertTrue((q[:, 1] <= q[:, 0] + 1e-9).all())
        self.assertGreater(np.abs(before - after).max(), 1e-5)

    def test_design_uses_path_specific_data(self):
        d = lab.design_rows(self.inputs)
        self.assertEqual([z.shape for z in d.values()], [(3, 83), (3, 22), (3, 6, 6)])
        self.assertEqual(len(np.unique(d["x"], axis=0)), 3)
        for i, r in enumerate(self.inputs):
            self.assertEqual(d["x"][i, 0], np.mean(r["margins"] >= 0.75))

    def test_isolated_suffixes_and_passes(self):
        """Tiny real attention blocks isolate batching from model download and Q8 decoding."""
        from types import SimpleNamespace

        import torch

        import llama
        from route_probe import KEYS, probe

        gen = torch.Generator().manual_seed(923)
        params = {
            name: torch.randn(32, 32, generator=gen) * 0.04
            for name in (
                "attention_wq",
                "attention_wk",
                "attention_wv",
                "attention_wo",
                "feed_forward_w1",
                "feed_forward_w2",
                "feed_forward_w3",
            )
        }
        params.update(attention_norm=torch.ones(32), ffn_norm=torch.ones(32))
        block = llama.Block(params, heads=4).requires_grad_(False)
        base = SimpleNamespace(
            device="cpu",
            dtype=torch.float32,
            embedding=torch.randn(265, 32, generator=gen),
            resident=True,
            vocab={(" " + c).encode(): (259 + j, 1) for j, c in enumerate("ABCDEF")},
            blocks={str(i): block for i in range(32)},
            check_file=lambda: None,
            readout=lambda x, a: x + a,
        )
        rows = [{k: r[k].tolist() for k in KEYS} for r in self.inputs]
        steps = []
        with patch("route_llama.decoder_rows", return_value=base.embedding[-6:]):
            full = probe(
                base, copy.deepcopy(rows), lambda _, step, total: steps.append(step)
            )
            single = probe(base, copy.deepcopy(rows[1:2]), None)
        self.assertEqual(steps, list(range(1, 33)) * 2)
        check_probe(full, rows, "cpu")
        for a, b in zip(full["passes"], single["passes"], strict=True):
            np.testing.assert_allclose(a["logits"][1], b["logits"][0], atol=0.0001)
            self.assertNotEqual(a["scan_id"], b["scan_id"])
            self.assertFalse(np.allclose(a["logits"][0], a["logits"][1]))

    def test_pins_and_reliability(self):
        params = model.bundle()
        with patch.object(model, "PIN", "tampered"), self.assertRaises(ValueError):
            model.bundle()
        self.assertAlmostEqual(float(params["gate"].sum()), 1)
        self.assertTrue((params["gate"] >= 0).all())
        report = json.loads((OUT / "training.json").read_text())
        self.assertEqual(report["sha256"], model.PIN)
        self.assertEqual(report["fit_probes"], 8 * report["fit_paths"])
        self.assertEqual(
            report["paths"],
            sum([report[k] for k in ("fit_paths", "validation_paths")])
            + sum(report["gate"][k] for k in ("calibration_paths", "check_paths")),
        )

    def test_locked_cities(self):
        names = PROTOCOL["test"] + PROTOCOL["previous_examples"]
        self.assertEqual(len({digest(scenario(c, at=self.at)) for c in names}), 50)
        self.assertEqual(PROTOCOL["audit_draws"], 8192)
        self.assertNotEqual(
            PROTOCOL["input_seed_suffix"], PROTOCOL["audit_seed_suffix"]
        )
        with self.assertRaises(ValueError):
            evaluate([])

    def test_archive(self):
        archive = (OUT / "predictions.json.gz").read_bytes()
        results = json.loads((OUT / "evaluation.json").read_text())
        self.assertEqual(
            results["predictions_sha256"], hashlib.sha256(archive).hexdigest()
        )
        reports = json.loads(gzip.decompress(archive))
        self.assertEqual(len(reports), 50)
        self.assertEqual(len({r["scenario_id"] for r in reports}), 50)
        self.assertTrue(all("audit" not in r for r in reports))
        report = reports[0]
        self.assertEqual(report["context"], self.context)
        self.assertEqual(len(review(report)["paths"]), 3)
        probe = report["inference"]["probe"]
        weights = model.votes(probe)
        np.testing.assert_allclose(weights.sum(-1), 1)
        self.assertTrue(
            all(
                weights[i, 1, j] == 0
                for i, j in enumerate(probe["passes"][0]["chosen"])
            )
        )
        altered = copy.deepcopy(probe)
        altered["passes"][1]["scan_id"] = altered["passes"][0]["scan_id"]
        with self.assertRaises(RuntimeError):
            check_probe(altered, self.inputs, probe["device"])
        with self.assertRaises(RuntimeError):
            check_probe(probe, self.inputs[::-1], probe["device"])
        report["routes"][0]["score"] += 1
        report["receipt_sha256"] = digest(
            {k: v for k, v in report.items() if k != "receipt_sha256"}
        )
        with self.assertRaises(ValueError):
            review(report)

    def test_table(self):
        with (OUT / "comparison.csv").open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["set"] == "test"]
        for r in rows:
            for k in (*METRICS, "reference"):
                r[k] = float(r[k])
        result = evaluate(rows)
        recorded = json.loads((OUT / "evaluation.json").read_text())
        for name in METRICS:
            self.assertAlmostEqual(
                result["metrics"][name]["mae"], recorded["metrics"][name]["mae"]
            )
        self.assertEqual(result["paths"], 144)


if __name__ == "__main__":
    unittest.main()
