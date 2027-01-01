"""Loopback integration tests, using the released standalone model and no cloud keys."""

import hashlib
import importlib.util
import io
import json
import os
import secrets
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from wsgiref.simple_server import WSGIRequestHandler, make_server

import inference_service as service
import live_client
import weights
from live_client import (
    Client,
    decode,
    encode,
    fields,
    new_key,
    post,
    read_secret,
    unpack,
)
from qrs_internal_auth import sign_request, verify_response
from smoke_live import cases, measure


class Quiet(WSGIRequestHandler):
    def log_message(self, *args):
        pass


@contextmanager
def listener(app):
    with make_server("127.0.0.1", 0, app, handler_class=Quiet) as httpd:
        worker = threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}"
        finally:
            httpd.shutdown()
            worker.join(timeout=2)


class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = service.Model("cpu", expected="cpu")
        cls.token = secrets.token_bytes(48)
        cls.scene = cases()[0][0]

    def setUp(self):
        self.url = self.enterContext(
            listener(service.PrivateAPI(self.model, self.token))
        )
        self.client = Client(self.url, self.token, "cpu")

    def send(self, body, **kwargs):
        headers = sign_request(self.token, body, **kwargs)
        headers["Content-Type"] = "application/json"
        status, meta, data = post(self.url + "/v1/classify", body, headers, 2)
        if status != 401:
            self.assertTrue(
                verify_response(
                    self.token,
                    headers["X-QRS-Nonce"],
                    data,
                    meta.get("X-QRS-Response-Signature"),
                )
            )
        return status, decode(data)

    def test_both_sources_and_review(self):
        report = measure(self.client, 1)
        self.assertEqual(report["checks"], 8)
        self.assertEqual([x["label"] for x in report["records"]].count(None), 2)

    def test_missing_observations(self):
        result = self.client.predict({"scene": {}})
        self.assertIsNone(result["label"])
        self.assertEqual(result["action"], "[action]review[/action]")

    def test_qrs_schema(self):
        status, data = self.send(
            encode(
                {
                    "scene": dict(
                        self.scene,
                        location="redacted",
                        vehicle_type="car",
                        quantum_results="aux",
                    )
                }
            )
        )
        self.assertEqual(
            (status, data["schema"], data["label"]), (200, "qrs-risk-v1", "Low")
        )
        self.assertNotIn(b"redacted", encode(data))
        self.assertTrue(data["review_required"])
        self.assertEqual(data["source"], "Roadscanner")

    def test_authentication_required(self):
        with self.assertRaises(RuntimeError):
            Client(self.url, secrets.token_bytes(40), "cpu").predict(self.scene)
        status, _, _ = post(
            self.url + "/v1/classify", encode({"scene": self.scene}), {}, 2
        )
        self.assertEqual(status, 401)
        self.assertEqual(
            self.send(encode({"scene": self.scene}), timestamp=int(time.time()) - 60)[
                0
            ],
            401,
        )

    def test_reuse_and_malformed_inputs(self):
        body = encode({"scene": self.scene})
        nonce = secrets.token_hex(16)
        self.assertEqual(self.send(body, nonce=nonce)[0], 200)
        self.assertEqual(self.send(body, nonce=nonce)[0], 409)
        for payload in (
            b'{"scene":{},"scene":{}}',
            b"[]",
            b'{"scene":{"other":"a"}}',
            encode(self.scene),
            b"{",
        ):
            self.assertEqual(self.send(payload)[0], 400)

    def test_different_model_fails_closed(self):
        with self.assertRaises(RuntimeError):
            Client(self.url, self.token, "h200").predict(self.scene)
        info = self.client.status()
        with self.assertRaises(RuntimeError):
            live_client.require_backend(dict(info, sha256="invalid"), "cpu")

    def test_wrong_response_signature(self):
        with (
            patch("live_client.post", return_value=(200, {}, b'{"label":"Low"}')),
            self.assertRaises(RuntimeError),
        ):
            self.client.predict(self.scene)

    def test_local_only(self):
        for bad in (
            "http://example.org",
            "http://example.org@127.0.0.1",
            "http://localhost:0",
            "ftp://localhost",
            "http://localhost/a",
        ):
            with self.assertRaises(ValueError):
                live_client.origin(bad)

    def test_naza_metadata_and_inputs(self):
        source, scene = unpack(
            {
                "input": dict(self.scene, location="discard"),
                "result": "High",
                "prompt": "discard",
            }
        )
        self.assertEqual(source, "NAZA")
        self.assertEqual(scene, self.scene)
        self.assertEqual(
            self.client.predict({"input": scene, "result": "High"})["label"], "Low"
        )
        for invalid in (
            {"weather": "rain\nstorm"},
            {"traffic": False},
            {"store": "1"},
            {"obstacles": "x" * 513},
        ):
            with self.assertRaises(ValueError):
                fields(invalid)

    @unittest.skipUnless(
        importlib.util.find_spec("cryptography"), "install requirements-live.txt"
    )
    def test_remote_bridge_freshness_and_privacy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "remote.key"
            new_key(path, True)
            app = service.SealedAPI(self.model, path)
            remote_url = self.enterContext(listener(app))
            remote = service.Remote(remote_url, path, "cpu")
            captured = []

            def record(url, body, *args, **kwargs):
                captured.append(body)
                return post(url, body, *args, **kwargs)

            with patch("inference_service.post", side_effect=record):
                data = remote.classify(
                    dict(self.scene, location="private", destination="private")
                )
            self.assertEqual(data["label"], "Low")
            self.assertNotIn(b"urban", captured[0])
            self.assertNotIn(b"private", app.box.decrypt(captured[0]))
            self.assertEqual(post(remote.url, captured[0], {}, 2)[0], 403)
            self.assertEqual(post(remote.url, b"plaintext", {}, 2)[0], 403)
            self.assertEqual(post(remote_url + "/v1/classify", b"{}", {}, 2)[0], 404)
            bridge = self.enterContext(listener(service.PrivateAPI(remote, self.token)))
            self.assertEqual(measure(Client(bridge, self.token, "cpu"), 1)["checks"], 8)
            with self.assertRaises(RuntimeError):
                service.Remote(remote_url, path, "h200").status()
            old = app.box.encrypt(encode({"reply_to": "invalid", "result": data}))
            with (
                patch("inference_service.post", return_value=(200, {}, old)),
                self.assertRaises(RuntimeError),
            ):
                remote.classify(self.scene)

    def test_private_key_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "local.key"
            new_key(key)
            self.assertGreaterEqual(len(read_secret(key)), 32)
            with self.assertRaises(FileExistsError):
                new_key(key)
            if os.name != "nt":
                key.chmod(0o644)
                with self.assertRaises(PermissionError):
                    read_secret(key)


class ArtifactTests(unittest.TestCase):
    def test_pins_and_bundles(self):
        from llama import SHA, URL

        self.assertEqual(SHA, weights.FILES["llama.bin"][1])
        self.assertEqual(URL, weights.BASE_URL)
        published = {}
        for filename in ("SHA256SUMS", "SHA256SUMS.base"):
            for line in Path(filename).read_text().splitlines():
                digest, name = line.split()
                published[name] = digest
        self.assertEqual(published, {name: d for name, (_, d) in weights.FILES.items()})
        for name in weights.BUNDLES["release"]:
            weights.verify_file(name, Path(name))

    def test_choice_lists(self):
        from simulate import ALT, FLOW, GROUND, OBJECT, ROAD, SKY

        choices = json.loads(Path("live_choices.json").read_text())
        for field, i, table in zip(
            live_client.FIELDS,
            (4, 0, 2, 3, 1),
            (ROAD, SKY, FLOW, OBJECT, GROUND),
            strict=True,
        ):
            self.assertEqual(set(choices[field]), set(ALT[i]) | {r[0] for r in table})

    def test_atomic_download(self):
        class Response(io.BytesIO):
            status = 200

            def geturl(self):
                return "https://example.org/checkpoint"

        item = "cpu/report.json"
        source = Path(item).read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / item
            part = target.with_name(target.name + ".part")
            for bad in (source + b"x", b"x" * len(source)):
                with (
                    patch("urllib.request.urlopen", return_value=Response(bad)),
                    self.assertRaises(ValueError),
                ):
                    weights.fetch(item, target)
                self.assertFalse(target.exists())
                self.assertEqual(part.stat().st_size, 0)
            with (
                patch(
                    "urllib.request.urlopen",
                    side_effect=[
                        Response(source[:-1]),
                        OSError(),
                        OSError(),
                        OSError(),
                    ],
                ),
                patch("weights.time.sleep"),
                self.assertRaises(OSError),
            ):
                weights.fetch(item, target)
            self.assertFalse(target.exists())
            self.assertEqual(part.read_bytes(), source[:-1])
            partial = Response(source[-1:])
            partial.status = 206
            partial.headers = {
                "Content-Range": f"bytes {len(source) - 1}-{len(source) - 1}/{len(source)}"
            }
            with patch("urllib.request.urlopen", return_value=partial) as download:
                weights.fetch(item, target)
                self.assertEqual(
                    download.call_args.args[0].headers["Range"],
                    f"bytes={len(source) - 1}-",
                )
            self.assertFalse(part.exists())
            self.assertEqual(
                hashlib.sha256(target.read_bytes()).hexdigest(), weights.FILES[item][1]
            )
            target.write_bytes(b"keep me")
            with self.assertRaises(ValueError):
                weights.fetch(item, target)
            self.assertEqual(target.read_bytes(), b"keep me")
