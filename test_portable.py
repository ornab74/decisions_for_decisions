"""The fast test suite also runs in PyInstaller's build environment without Torch."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

from app import replay
from local_engine import OfflineClient, raster, trajectories
from smoke_live import cases
from terminal_ui import Terminal


class Portable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = OfflineClient()

    def test_frozen_seattle(self):
        result = replay(self.client)
        self.assertEqual(result["label"], "Low")
        self.assertEqual(result["backend"]["kind"], "replay")
        self.assertEqual(result["lattice"]["member_bands"], ["Low"] * 5)
        self.assertAlmostEqual(
            result["lattice"]["nonlocal"]["scores"]["Low"], 0.6087777805, places=6
        )

    def test_closed_set(self):
        with self.assertRaises(ValueError):
            self.client.scenario_client.predict({"location": "Seattle, WA"})
        for scene, expected in cases():
            self.assertEqual(self.client.predict(scene)["label"], expected)

    def test_novelty_at_fifteen_percent(self):
        scene = {
            "road_type": "city street",
            "weather": "high clouds with clear view",
            "traffic": "cars moving at steady intervals",
            "obstacles": "no obstacles in sight",
            "sensor_notes": "stones scattered on pavement",
        }
        result = self.client.predict(scene)
        self.assertIn("unfamiliar wording", result["flags"])
        self.assertIsNone(result["label"])
        self.assertAlmostEqual(
            result["answers"]["risk"]["scores"]["High"], 0.9920144, places=5
        )

    def test_raster(self):
        x, y = trajectories()
        self.assertEqual(len(x), len(y))
        self.assertEqual(len(x), 360)
        with self.assertRaises(ValueError):
            raster(np.zeros_like(x[0]))
        for ix in (0, 11, 26, 157):
            for value in raster(x[ix]).values():
                self.assertTrue(0 <= value <= 1)

    def test_keyboard(self):
        ui = Terminal(self.client, plain=True)
        with (
            redirect_stdout(io.StringIO()) as buf,
            patch(
                "builtins.input",
                side_effect=[
                    "Seattle, WA",
                    "/grid",
                    "/scanner",
                    "/scene",
                    "urban | rain | moderate | none | wet road",
                    "/history",
                    "/clear",
                    "/q",
                ],
            ),
        ):
            ui.run()
        self.assertIn("28 scenarios", buf.getvalue())
        self.assertIn("Medium", buf.getvalue())
        self.assertIn("Roadscanner", buf.getvalue())
        self.assertFalse(ui.history)
