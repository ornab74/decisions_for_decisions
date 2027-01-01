"""Offline interface, numerical invariants and recorded inference regression."""

import json
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np

import route_lab as lab
from grid_spec import digest
from route_map import MID, WIDTH, build, corridor
from route_quantum import bell, evolve, shell
from route_review import review, teleport, validate
from route_world import burden, draws, inverse, scenario


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.at = datetime(2027, 1, 1, 6, 30, tzinfo=UTC)
        cls.ctx = scenario("London UK", at=cls.at)
        cls.maps, cls.paths = build(cls.ctx)
        _, (cls.base, cls.links, _, cls.queue) = corridor(
            cls.ctx, cls.maps, cls.paths[0]
        )
        cls.channel = shell(cls.ctx)

    def test_origin(self):
        self.assertEqual(self.ctx["origin_source"], "ASSUMED-IMPOSSIBLE")
        imported = scenario("Sydney Australia", "-33.946,151.177", at=self.at)
        self.assertEqual(imported["origin_source"], "IMPORTED")
        self.assertEqual(imported["path"][0], [-33.946, 151.177])
        self.assertLess(inverse([0, -179.95], [0, 179.95])[0], 12)

    def test_invalid(self):
        for kwargs in [
            {"seed": True},
            {"seed": -1},
            {"origin": "London UK"},
            {"origin": "Sydney, AU"},
            {"at": datetime(2026, 1, 1)},
        ]:
            with self.assertRaises(ValueError):
                scenario("London UK", **kwargs)

    def test_routes_share_terrain(self):
        self.assertEqual(len({y.tobytes() for y in self.paths}), 3)
        for ys in self.paths:
            self.assertEqual((ys[0], ys[-1]), (MID, MID))
            self.assertLessEqual(abs(np.diff(ys)).max(), 2)
            self.assertFalse((self.maps[4] & ~self.maps[5])[ys, np.arange(WIDTH)].any())
            path, (_b, _l, km, q) = corridor(self.ctx, self.maps, ys)
            self.assertEqual(path[::32], self.ctx["path"][::32])
            self.assertEqual(q.shape, (32, 21, 21))
            self.assertTrue((km > 0).all() and (q >= 0).all() and (q <= 1).all())

    def test_teleportation(self):
        for v in [0, 0.2, 0.89, 1]:
            for x in [0, 0.23, 1]:
                result = teleport(v, x)
                self.assertLess(result["uncorrected_distance"], 1e-12)
                self.assertAlmostEqual(result["fidelity"], (1 + v) * 0.5)
                self.assertAlmostEqual(
                    result["reconstructed_probability"], v * x + (1 - v) / 2
                )

    def test_bell(self):
        d = bell(1, 42)
        self.assertAlmostEqual(d["analytic"], 2 * np.sqrt(2))
        self.assertLess(abs(d["analytic"] - d["sampled"]), 0.12)
        self.assertEqual(d["mutual_information_bits"], 2)
        self.assertEqual(bell(0, 42)["mutual_information_bits"], 0)

    def test_trace(self):
        v = self.channel["visibility"]
        k, q = evolve(self.base, self.links, v)
        _, ideal = evolve(self.base, self.links, v, coherent=True)
        self.assertAlmostEqual(ideal["purity"], 1.0)
        self.assertLess(q["purity"], 1.0)
        self.assertGreaterEqual(q["zone_site_information_bits"], 0.0)
        self.assertLess(q["unitary_error"], 1e-10)
        self.assertAlmostEqual(sum(q["probability"]), 1)
        self.assertGreater(abs(k - self.links).max(), 0.01)
        self.assertTrue(
            (k[np.abs(np.subtract.outer(np.arange(32), np.arange(32))) < 4] == 0).all()
        )
        with self.assertRaises(ValueError):
            evolve(self.base, self.links, [float("nan")] * 32)

    def test_missing_and_drift(self):
        k, _ = evolve(self.base, self.links, shell(self.ctx, drop=True)["visibility"])
        np.testing.assert_allclose(k, self.links)
        self.assertLess(shell(self.ctx, corrupt=True)["active"], self.channel["active"])
        self.assertLess(
            np.mean(shell(self.ctx, drift=0.2)["visibility"]),
            np.mean(self.channel["visibility"]),
        )

    def test_no_lookahead(self):
        a = draws(self.base, self.links, 33, 30)
        b = draws(self.base, self.links, 33, 30, coupled=False)
        c = draws(self.base, self.links * 0, 33, 30)
        np.testing.assert_allclose(b, c)
        self.assertGreater(abs(a - b).max(), 0.01)
        self.assertEqual(burden(np.zeros((32, 6))), 0)
        self.assertEqual(burden(np.ones((32, 6))), 1)
        self.assertTrue(np.all((a >= 0) & (a <= 1)))

    def test_receipt(self):
        d = json.loads((Path(__file__).parent / "routes/london.json").read_text())
        validate(d)
        check = review(d)
        self.assertEqual(len(check["paths"]), 3)
        d["routes"][0]["score"] = 0
        with self.assertRaises(ValueError):
            validate(d)
        d["actual_location"] = "guessed"
        d["receipt_sha256"] = digest(
            {k: v for k, v in d.items() if k != "receipt_sha256"}
        )
        with self.assertRaises(ValueError):
            validate(d)

    def test_model_integrity(self):
        with patch.object(lab, "HEADS_SHA", "0" * 64), self.assertRaises(ValueError):
            lab.weights()

    def test_hypothesis_lock_and_swaps(self):
        from scripts.check_road_link import compare, lock

        record = lock(Path(__file__).parent / "routes/london.json")
        self.assertEqual(set(record), {"receipt", "world", "quantum", "classical"})
        # Arithmetic fixture, no real outcomes.
        other = {**record, "receipt": "other", "world": "different"}
        pairs = [{"event": record["receipt"], "matched_non_event": "other"}]
        result = compare([record, other], pairs)
        self.assertEqual(result["two_sided_swap_p"], 1.0)
        self.assertFalse(result["physical_link_established"])
        with self.assertRaises(ValueError):
            compare([record, other], pairs * 2)
        with self.assertRaises(ValueError):
            compare([record, record], pairs)

    def test_requires_fresh_local_llama(self):
        with self.assertRaises(ValueError):
            lab.scan(object(), "London UK")

        class Same:
            def route_choices(self, prompts):
                return {
                    "logits": [list(range(6))] * 4,
                    "inference": {"scan_id": "same"},
                    "backend": {},
                }

        with self.assertRaisesRegex(RuntimeError, "two-pass"):
            lab.scan(Same(), "London UK", at=self.at)


if __name__ == "__main__":
    unittest.main()
