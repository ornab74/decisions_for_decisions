"""Single-model service and an optional encrypted transport for a remote node."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import threading
import time
from http import HTTPStatus
from pathlib import Path

from live_client import (
    ROUTES,
    decode,
    encode,
    fields,
    origin,
    post,
    read_secret,
    require_backend,
    unpack,
)
from qrs_internal_auth import require_shared_secret, sign_response, verify_request
from weights import BUNDLES, FILES, verify_file

logger = logging.getLogger(__name__)


class ReplayWindow:
    """Bounded single-process cache. Keep IDs through the entire clock skew window."""

    def __init__(self):
        self.seen = {}
        self.lock = threading.Lock()

    def claim(self, nonce):
        with self.lock:
            now = time.monotonic()
            while self.seen:
                first = next(iter(self.seen))
                if self.seen[first] + 125 >= now:
                    break
                self.seen.pop(first)
            if nonce in self.seen or len(self.seen) >= 16384:
                return False
            self.seen[nonce] = now
            return True


class Model:
    def __init__(self, folder, base=None, expected="any"):
        import road

        folder = Path(folder)
        for name in BUNDLES["decision" if base else "cpu"]:
            verify_file(name, folder / Path(name).name)
        self.predict = road.load(folder, base)
        self.gate = threading.BoundedSemaphore(1)
        if base:
            self.predict_many = self._classify_many
        info = {
            "ready": True,
            "kind": "llama" if base else "cpu",
            "device": road.torch.cuda.get_device_name(0)
            if road.torch.cuda.is_available()
            else "CPU",
            "sha256": FILES["h200/model.pt" if base else "cpu/model.pt"][1],
            "base_sha256": FILES["llama.bin"][1] if base else None,
            "training": "SIMULATED",
            "instance": secrets.token_hex(6),
        }
        self.info = require_backend(info, expected)
        example = {
            "road_type": "urban",
            "weather": "clear",
            "traffic": "low",
            "obstacles": "none",
            "sensor_notes": "dry road",
        }
        if self.predict(example)["label"] != "Low":
            raise RuntimeError("Warm-up prediction failed")
        print(json.dumps({"loaded": self.info}), flush=True)

    def status(self):
        return self.info

    def _classify_many(self, scenes, source, progress=None):
        if not self.gate.acquire(timeout=2):
            raise RuntimeError("Busy")
        try:

            def update(_, done, total):
                if progress:
                    progress(done, total)

            out = self.predict.many([fields(scene) for scene in scenes], update)
            return [dict(row, backend=self.info, source=source) for row in out]
        finally:
            self.gate.release()

    def classify(self, scene):
        if not self.gate.acquire(timeout=2):
            raise RuntimeError("Busy")
        try:
            started = time.perf_counter()
            try:
                result = self.predict(fields(scene))
            except ValueError:
                result = {
                    "label": None,
                    "action": "[action]review[/action]",
                    "answers": {},
                    "flags": ["Missing or unsupported observation"],
                    "review_required": True,
                    "training": "SIMULATED",
                    "input": "IMPORTED",
                    "output": "DERIVED",
                }
            return dict(
                result,
                backend=self.info,
                inference_ms=round(1000 * (time.perf_counter() - started), 2),
            )
        finally:
            self.gate.release()


def read_body(env, limit):
    length = int(env.get("CONTENT_LENGTH") or 0)
    if not 0 < length <= limit:
        raise ValueError("Invalid body length")
    return env["wsgi.input"].read(length)


def reply(start, code, value, token=None, nonce=None):
    binary = isinstance(value, bytes)
    body = value if binary else encode(value)
    headers = [
        ("Content-Type", "application/octet-stream" if binary else "application/json"),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
        ("X-Content-Type-Options", "nosniff"),
    ]
    if token is not None:
        headers.append(("X-QRS-Response-Signature", sign_response(token, nonce, body)))
    start(f"{code} {HTTPStatus(code).phrase}", headers)
    return [body]


class PrivateAPI:
    """The local Roadscanner contract, with separate NAZA and status calls."""

    def __init__(self, backend, token, destination_mode=None):
        self.destination_mode = destination_mode
        self.destination_slot = threading.BoundedSemaphore(1)
        self.backend = backend
        self.token = require_shared_secret(token)
        self.nonces = ReplayWindow()

    def __call__(self, env, start):
        method, path = env["REQUEST_METHOD"], env["PATH_INFO"]
        if method == "GET" and path == "/healthz":
            return reply(start, 200, {"status": "ok"})
        if method == "GET" and path == "/readyz":
            try:
                ready = self.backend.status()["ready"]
            except (OSError, RuntimeError, ValueError, KeyError):
                ready = False
            return reply(
                start,
                200 if ready else 503,
                {"ready": ready, "reason": "verified" if ready else "offline"},
            )
        if method != "POST" or path not in (
            *ROUTES.values(),
            "/v1/status",
            "/v1/scenarios",
        ):
            return reply(start, 404, {"error": "not_found"})
        try:
            body = read_body(env, 16384)
            headers = {
                "X-QRS-" + h: env.get("HTTP_X_QRS_" + h.upper(), "")
                for h in ("Nonce", "Timestamp", "Signature")
            }
            valid, nonce = verify_request(self.token, body, headers)
        except (ValueError, TypeError):
            valid = False
        if not valid:
            return reply(start, 401, {"error": "authentication_failed"})

        def signed(status, obj):
            return reply(start, status, obj, self.token, nonce)

        if not self.nonces.claim(nonce):
            return signed(409, {"error": "replayed_request"})
        if env.get("CONTENT_TYPE", "").split(";")[0] != "application/json":
            return signed(415, {"error": "content_type_must_be_json"})
        try:
            payload = decode(body)
            if path == "/v1/status":
                if payload != {"check": "status"}:
                    raise ValueError()
                return signed(200, {"backend": self.backend.status()})
            if path == "/v1/scenarios":
                from lattice import scenarios

                source = payload.get("source")
                scenes = scenarios()
                digest = hashlib.sha256(encode(scenes)).hexdigest()
                if source not in ROUTES or payload != {
                    "source": source,
                    "scenes_sha256": digest,
                }:
                    raise ValueError()
                if not hasattr(self.backend, "predict_many"):
                    return signed(
                        503, {"error": "Requires the local Llama batch engine"}
                    )
                if not self.destination_slot.acquire(blocking=False):
                    return signed(503, {"error": "Destination simulator busy"})
                try:
                    info = require_backend(self.backend.status(), "llama")
                    rows = self.backend.predict_many(scenes, source=source)
                    if (
                        len(rows) != len(scenes)
                        or self.backend.status() != info
                        or any(
                            row["backend"] != info
                            or row["inference"] != rows[0]["inference"]
                            for row in rows
                        )
                    ):
                        raise RuntimeError("Model changed")
                    return signed(
                        200,
                        {
                            "source": source,
                            "scenes_sha256": digest,
                            "backend": info,
                            "inference": rows[0]["inference"],
                            "results": [
                                {
                                    "label": r["label"],
                                    "flags": r["flags"],
                                    "answers": {"risk": r["answers"]["risk"]},
                                }
                                for r in rows
                            ],
                        },
                    )
                finally:
                    self.destination_slot.release()
            source, scene = unpack(payload)
            if ROUTES[source] != path:
                raise ValueError()
        except (TypeError, ValueError, RecursionError):
            return signed(400, {"error": "invalid_request"})
        except (OSError, RuntimeError):
            return signed(503, {"error": "Inference service unavailable"})
        if self.destination_mode and all(
            v.casefold() in ("", "unknown", "n/a") for v in scene.values()
        ):
            raw = payload.get("scene", payload)
            query = raw.get("destination") or (
                raw.get("location") if source == "NAZA" else None
            )
            if isinstance(query, str) and query.strip().casefold() not in (
                "",
                "unknown",
                "n/a",
            ):
                from destination import review

                if not self.destination_slot.acquire(blocking=False):
                    return signed(503, {"error": "Destination simulator busy"})
                try:
                    trip = review(
                        query,
                        self.backend.classify,
                        self.backend.status,
                        predict_many=getattr(self.backend, "predict_many", None),
                        source=source,
                        weather=self.destination_mode,
                    )
                    return signed(200, trip)
                except ValueError:
                    return signed(
                        422,
                        {
                            "label": None,
                            "review_required": True,
                            "error": "Check destination",
                        },
                    )
                except (RuntimeError, OSError, KeyError):
                    return signed(503, {"error": "Destination simulation unavailable"})
                finally:
                    self.destination_slot.release()
        try:
            result = self.backend.classify(scene)
            result.update(
                source=source, model=result["backend"]["kind"], schema="qrs-risk-v1"
            )
            return signed(200 if result["label"] else 422, result)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError):
            logger.error("Inference unavailable. No prediction returned.")
            return signed(503, {"error": "Inference unavailable. Check the backend."})


class SealedAPI:
    """Remote-only listener. No plaintext QRS, readiness, status or file endpoints."""

    def __init__(self, backend, key_file):
        from cryptography.fernet import Fernet

        self.box = Fernet(read_secret(key_file))
        self.nonces = ReplayWindow()
        self.backend = backend

    def __call__(self, env, start):
        from cryptography.fernet import InvalidToken

        if env["REQUEST_METHOD"] != "POST" or env["PATH_INFO"] != "/v1/sealed":
            return reply(start, 404, b"")
        try:
            envelope = decode(self.box.decrypt(read_body(env, 24576), ttl=60))
            nonce = envelope["request_id"]
            if (
                not isinstance(nonce, str)
                or len(nonce) != 32
                or not self.nonces.claim(nonce)
            ):
                raise ValueError()
            if envelope.keys() == {"request_id", "scene"}:
                scene = fields(envelope["scene"])
            elif envelope.keys() == {"request_id"}:
                scene = None
            else:
                raise ValueError()
        except (InvalidToken, KeyError, ValueError, TypeError, RecursionError):
            return reply(start, 403, b"")
        try:
            result = (
                self.backend.classify(scene)
                if scene is not None
                else {"backend": self.backend.status()}
            )
            data = self.box.encrypt(encode({"reply_to": nonce, "result": result}))
            return reply(start, 200, data)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError):
            logger.error("Remote inference unavailable")
            return reply(start, 503, b"")


class Remote:
    """Validate the remote device and checkpoint on every result. Never fall back."""

    def __init__(self, url, key_file, expected="h200"):
        from cryptography.fernet import Fernet

        self.url = origin(url, sealed=True) + "/v1/sealed"
        self.box = Fernet(read_secret(key_file))
        self.expected = expected

    def _send(self, scene=None):
        from cryptography.fernet import InvalidToken

        nonce = secrets.token_hex(16)
        payload = {"request_id": nonce}
        if scene is not None:
            payload["scene"] = fields(scene)
        try:
            code, _, data = post(
                self.url,
                self.box.encrypt(encode(payload)),
                {
                    "Content-Type": "application/octet-stream",
                    "Cache-Control": "no-store",
                },
                30 if scene is not None else 4,
                proxies=True,
            )
            if code != 200:
                raise RuntimeError("Remote model unavailable")
            value = decode(self.box.decrypt(data, ttl=60))
            if value["reply_to"] != nonce:
                raise RuntimeError("Mismatched inference reply")
            result = value["result"]
            require_backend(result["backend"], self.expected)
            return result
        except (KeyError, InvalidToken, ValueError, TypeError) as err:
            raise RuntimeError(
                "Unauthenticated response from the inference node"
            ) from err

    def status(self):
        return self._send()["backend"]

    def classify(self, scene):
        return self._send(scene)
