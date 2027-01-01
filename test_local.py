"""Tests for the packaged client that do not need the large weight files."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import app
import destination
import lattice
import local_runtime as runtime
from live_client import encode
from local_engine import LocalClient
from terminal_ui import Terminal
from weights import BUNDLES, FILES


class Local(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ, {"ROAD_REVIEW_HOME": str(self.folder), "ROAD_MODELS": ""}
            )
        )
        self.client = LocalClient()
        self.addCleanup(self.client.close)

    def test_one_bundle_both_devices(self):
        self.assertEqual(
            set(BUNDLES["inference"]),
            {"llama.bin", "h200/model.pt", "h200/report.json"},
        )
        self.assertEqual(sum(FILES[n][0] for n in BUNDLES["inference"]), 7236196898)
        self.assertNotIn("historical_v1.py", runtime.WORKER_FILES)
        self.assertNotIn("results/seattle.json", BUNDLES["destination"])
        for name in runtime.WORKER_FILES:
            self.assertTrue(Path(name).is_file())
        self.assertIn("torch==2.16.0+cpu", runtime.lockfile("cpu").read_text())
        self.assertIn("torch==2.11.0+cu128", runtime.lockfile("cuda").read_text())

    def test_no_replay_command_or_lexical_fallback(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            app.command_line(["replay"])
        with (
            patch("subprocess.Popen") as start,
            patch("urllib.request.urlopen") as network,
        ):
            with self.assertRaisesRegex(RuntimeError, "Missing"):
                destination.via_client(self.client, "Seattle, WA")
            with self.assertRaisesRegex(RuntimeError, "Missing"):
                self.client.predict(lattice.scenarios()[0])
            network.assert_not_called()
            start.assert_not_called()

    def test_close_cancels_download_and_disallows_reload(self):
        self.client.shutdown()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.client.emit("llama.bin", 12, 100)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.client.status()

    def test_partial_model_is_not_ready(self):
        dest = self.folder / "models" / "h200"
        dest.mkdir(parents=True)
        (dest / "report.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "size"):
            self.client.status()

    def test_terminal_persists_directory_and_processor(self):
        t = Terminal(self.client, plain=True)
        with (
            redirect_stdout(io.StringIO()) as buf,
            patch(
                "builtins.input",
                side_effect=[
                    "/device cuda",
                    "/folder " + str(self.folder / "two words"),
                    "/verify",
                    "/models",
                    "Seattle, WA",
                    "/q",
                ],
            ),
        ):
            t.run()
        self.assertIn("No decision", buf.getvalue())
        self.assertFalse(t.history)
        self.assertEqual(runtime.settings(), (self.folder / "two words", "cuda"))

    def test_refuse_legacy_service_before_sending_location(self):
        from unittest.mock import Mock

        caller = Mock()
        with self.assertRaisesRegex(RuntimeError, "Road review 3"):
            destination.review("Seattle, WA", caller, lambda: {"kind": "llama"})
        caller.assert_not_called()

    def test_require_every_layer_for_each_request(self):
        info = {"engine": "cpu"}
        scene = lattice.scenarios()[0]

        class Process:
            stdin = io.BytesIO()

        def answer(progress):
            for n in range(1, 32):
                progress("Llama", n, 32)
            return {"request_id": "test", "results": [{}]}

        with (
            patch.object(self.client, "status", return_value=info),
            patch.object(self.client, "receive", side_effect=answer),
            patch.object(self.client, "close"),
            patch.object(self.client, "proc", Process()),
            patch("secrets.token_hex", return_value="test"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Incomplete local"):
                self.client.predict(scene)
            self.assertIn(
                encode({"scenes": [scene], "request_id": "test"}),
                Process.stdin.getvalue(),
            )

    def test_worker_environment_excludes_service_key(self):
        with patch.dict(os.environ, {"QRS_LLAMA_API_TOKEN": "local-test-value"}):
            self.assertNotIn("QRS_LLAMA_API_TOKEN", runtime.process_options()["env"])
