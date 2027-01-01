"""Offline regression checks for matching, provenance and the frozen one-field path."""

import gzip
import hashlib
import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np

import destination
import field_test
import flow_model
import historical_v1 as local_engine
import lattice
import metar
from live_client import LABELS, encode
from places import distances, resolve

AT = datetime(2027, 1, 1, 3, 57, tzinfo=UTC)


class PlaceTests(unittest.TestCase):
    def test_city_identity(self):
        place = resolve("Seattle, Washington")
        self.assertEqual(place, resolve("King St, Seattle, WA 98102"))
        self.assertEqual(place, resolve("Seattle WA"))
        self.assertEqual(place.clock(AT)[0].hour, 19)
        self.assertEqual(resolve("NYC"), resolve("New York, NY"))
        self.assertEqual(resolve("London, UK"), resolve("London, England"))
        self.assertEqual(resolve("Sydney, AU").name, "Sydney, NSW, AU")
        self.assertEqual(resolve("Sao Paulo, BR"), resolve("São Paulo, BR"))

    def test_no_silent_reassignment(self):
        for value in (
            "",
            "Springfield",
            "Seattle, Canada",
            "Unknown place, Washington",
            "London, Scotland",
            "Seattle\nWA",
            "90.1, 20",
            "10,-181",
            "X" * 257,
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve(value)

    def test_coordinates(self):
        point = resolve("0,179.99")
        self.assertIsNone(point.people)
        self.assertEqual(point.clock(AT)[1], "approximate solar")
        self.assertAlmostEqual(distances(0, 179.99, [(0, -179.99)])[0], 2.224, places=2)


class ReportTests(unittest.TestCase):
    def test_age_distance_missing_repeats_and_flags(self):
        data = """station_id,observation_time,latitude,longitude,temp_c,visibility_statute_mi,wx_string,no_signal
KSEA,2027-01-01T03:20:00Z,47.61,-122.33,10,10+,,FALSE
KSEA,2027-01-01T03:40:00Z,47.61,-122.33,1,0.25,FG,FALSE
FUTR,2027-01-01T03:58:00Z,47.61,-122.33,1,0.25,FG,FALSE
FLAG,2027-01-01T03:30:00Z,47.61,-122.33,1,1,-RA,TRUE
OLD,2027-01-01T02:26:00Z,47.61,-122.33,1,0.25,FG,FALSE
NAN,2027-01-01T03:20:00Z,47.61,-122.33,nan,10+,,FALSE
FAR,2027-01-01T03:20:00Z,51.61,-122.33,10,10+,,FALSE
"""
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "cache.gz"
            p.write_bytes(gzip.compress(data.encode()))
            rows, sha, state = destination.weather_at(
                resolve("Seattle, WA"), AT, "cached", p
            )
            self.assertEqual(sha, hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertEqual(state, "recent")
            self.assertEqual([r["station"] for r in rows], ["KSEA"])
            self.assertEqual(rows[0]["age_min"], 17)
            self.assertGreater(lattice.from_station(rows[0])[-1], 0.6)
            with patch.object(metar, "MAX_INFLATED", 10), self.assertRaises(ValueError):
                metar.load_cache(p)
            p.write_bytes(b"bad")
            self.assertEqual(
                destination.weather_at(resolve("Seattle, WA"), AT, "cached", p),
                ([], None, "weather unavailable"),
            )

    def test_no_default_network(self):
        with (
            patch.object(metar, "refresh", side_effect=AssertionError),
            patch.object(metar, "load_cache", side_effect=AssertionError),
        ):
            self.assertEqual(
                destination.weather_at(resolve("0,0"), AT, "simulation", None),
                ([], None, "off"),
            )


class LatticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.place = resolve("Seattle, WA")
        cls.engine = local_engine.FrozenScenarios()

    def test_norm_and_zero_coupling(self):
        amp = lattice.state(0.5, 0.2, 0.4, 0.3)
        self.assertEqual(np.count_nonzero(amp), 16)
        self.assertAlmostEqual(float(amp @ amp), 1)
        p = lattice.field(self.place, AT, [], 0)
        np.testing.assert_array_equal(p["mass"], p["local_mass"])
        np.testing.assert_allclose(p["joint"], p["local_joint"])
        self.assertAlmostEqual(p["mass"].sum(), 1)
        self.assertEqual(p["members"].shape, (5, 7, 4))
        self.assertAlmostEqual(p["joint"].sum(), 1, places=5)
        with self.assertRaises(ValueError):
            lattice.walk(amp, np.zeros(81), float("nan"))

    def test_median_and_invalid_scores(self):
        self.assertEqual(lattice.decision(np.array([0.5, 0.3, 0.2]))["label"], "Medium")
        for raw in ([0.0, 0.0, 0.0], [1.5, -0.5, 0.0], [np.nan, 1, 0]):
            with self.assertRaises(ValueError):
                lattice.decision(np.array(raw))
        with self.assertRaises(ValueError):
            lattice.integrate({}, np.zeros((28, 3)))

    def test_flow_tamper_and_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "wrong.npz"
            bad.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                flow_model.load(bad)
        for x in (np.zeros((8, 7)), np.full((3, 6), np.nan), np.full((1, 6), -1)):
            with self.assertRaises(ValueError):
                flow_model.probability(x)

    def test_archived_v1_seattle_input_is_never_a_model_prompt(self):
        called = []

        def predict(scene):
            called.append(scene)
            return self.engine.predict(scene)

        out = local_engine.review("Seattle, WA", predict, self.engine.status, now=AT)
        self.assertEqual(called, lattice.scenarios())
        self.assertEqual(len({encode(s) for s in called}), 28)
        self.assertNotIn(b"Seattle", encode(called))
        self.assertEqual(out["current_location"], "UNKNOWN")
        self.assertEqual(out["observed_road_risk"], "UNKNOWN")
        self.assertEqual(out["label"], "Low")
        self.assertTrue(out["simulation_only"] and out["review_required"])
        self.assertFalse(out["control"]["used_for_decision"])
        self.assertEqual(out["control"]["ordinary_matches"], 1)
        self.assertAlmostEqual(sum(out["lattice"]["mass"]), 1, places=6)
        self.assertLessEqual(out["lattice"]["risk_entropy_bits"], np.log2(len(LABELS)))
        receipt = out.pop("receipt_sha256")
        out.pop("elapsed_ms")
        self.assertEqual(receipt, hashlib.sha256(encode(out)).hexdigest())

    def test_deny_abstentions_or_backend_changes(self):
        for what in ("flags", "status"):

            def predict(scene, which=what):
                answer = self.engine.predict(scene)
                if which == "flags":
                    answer["flags"] = ["unsupported"]
                else:
                    answer["backend"]["device"] = "different"
                return answer

            with self.assertRaises(RuntimeError):
                local_engine.review("Seattle, WA", predict, self.engine.status, now=AT)

    def test_field_score_replay(self):
        folder = Path(__file__).parent / "results"
        report = field_test.compare(
            folder / "field-forecasts.json.gz", folder / "field-observations.json.gz"
        )
        saved = json.loads((folder / "field-scores.json").read_text())
        self.assertEqual(report["actual"], saved["actual"])
        self.assertEqual(report["eligible"] + sum(report["excluded"].values()), 529)
        self.assertIsNone(report["split"])
        self.assertEqual(
            report["comparison"]["destination"]["confusion"],
            [[12, 0, 0], [237, 0, 0], [162, 0, 0]],
        )
        self.assertEqual(report["paired_interval"], [0.0, 0.0])
