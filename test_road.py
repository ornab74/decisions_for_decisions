import io
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import llama
import road
from selector import Selector, action, circuit


class RoadTests(unittest.TestCase):
    def test_hash(self):
        with self.assertRaisesRegex(ValueError, "SHA256"):
            llama.verify(io.BytesIO(b"bad"))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "report.json").write_bytes(Path("demo/report.json").read_bytes())
            (path / "model.pt").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                road.load(path)

    def test_format(self):
        block = bytearray(struct.pack("<e", 0.5) + bytes(range(32)))
        x = llama.tensor(block, (0, (1, 32), 8), "cpu", torch.float32)
        torch.testing.assert_close(x.flatten(), torch.arange(32) * 0.5)
        self.assertEqual(llama.encode("hi", {b" hi": (42, 1), b" h": (9, 2)}), [1, 42])

    def test_gradient_and_causality(self):
        names = ["attention_" + s for s in ["wq", "wk", "wv", "wo"]] + [
            "feed_forward_w" + str(i) for i in [1, 2, 3]
        ]
        weights = {n: torch.randn(8, 8) / 4 for n in names}
        weights.update(attention_norm=torch.ones(8), ffn_norm=torch.ones(8))
        model = llama.Block(weights, 2)
        x = torch.randn(2, 5, 8)
        y = model(x)
        torch.testing.assert_close(y[:, :3], model(x[:, :3]))
        y.square().mean().backward()
        self.assertTrue(
            all(
                p.grad is not None and p.grad.isfinite().all()
                for p in model.parameters()
            )
        )

    def test_routing(self):
        samples, bits = circuit(74)
        np.testing.assert_array_equal(samples, circuit(74)[0])
        self.assertTrue(0 < bits <= 4)
        with self.assertRaises(ValueError):
            action("run")
        gate = Selector()(torch.randn(8, 3), torch.randn(8, 3))
        self.assertTrue(((gate >= 0) & (gate <= 1)).all())

    def test_group_split(self):
        rows = list(road.demo())
        road.dataset(rows)
        rows[0]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "leakage"):
            road.dataset(rows)

    def test_demo(self):
        predict = road.load("demo")
        import json

        for line, label in zip(
            Path("scenes.txt").read_text().splitlines(), road.LABELS
        ):
            self.assertEqual(predict(json.loads(line))["label"], label)
        for bad in [
            {},
            {"weather": "clear", "traffic": "low", "obstacles": "crash ahead"},
            {"weather": "ice", "traffic": "med", "obstacles": "none", "extra": 5},
        ]:
            with self.assertRaises(ValueError):
                predict(bad)
