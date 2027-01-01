"""Standard-library client shared by the desktop, the NAZA adapter and CLI."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from qrs_internal_auth import require_shared_secret, sign_request, verify_response

DEFAULT_ORIGIN = "http://127.0.0.1:8765"
DEFAULT_KEY = Path.home() / ".config" / "road-review" / "qrs.key"
FIELDS = ("road_type", "weather", "traffic", "obstacles", "sensor_notes")
LIMITS = dict(zip(FIELDS, (96, 96, 96, 512, 1000)))
LIMITS.update(location=256, vehicle_type=64, destination=256, quantum_results=2048)
SOURCES = ("NAZA", "Roadscanner")
LABELS = ("Low", "Medium", "High")
ROUTES = {"NAZA": "/v1/naza", "Roadscanner": "/v1/classify"}


def encode(value):
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def decode(data):
    def object_from_pairs(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return obj

    result = json.loads(data.decode("utf-8"), object_pairs_hook=object_from_pairs)
    if not isinstance(result, dict):
        raise TypeError("Expected a JSON object")
    return result


def fields(scene):
    """Strip identifiers and auxiliary scanner text before crossing the network."""
    if not isinstance(scene, dict) or set(scene) - LIMITS.keys() - {"store"}:
        raise ValueError("Unsupported scene fields")
    if "store" in scene and type(scene["store"]) is not bool:
        raise ValueError("Invalid store setting")
    for k, v in scene.items():
        if k == "store":
            continue
        if not isinstance(v, str) or len(v) > LIMITS[k] or any(ord(c) < 32 for c in v):
            raise ValueError(f"Invalid {k}")
    return {key: scene.get(key, "").strip() for key in FIELDS}


def unpack(payload):
    if not isinstance(payload, dict):
        raise TypeError("Expected a scene object")
    if payload.keys() == {"scene"}:
        return "Roadscanner", fields(payload["scene"])
    if "input" in payload:
        if payload.keys() - {"input", "prompt", "result", "timestamp"}:
            raise ValueError("Unrecognized NAZA export")
        return "NAZA", fields(payload["input"])
    return "NAZA", fields(payload)


def read_secret(path):
    path = Path(path).expanduser()
    if path.is_symlink() or (os.name != "nt" and path.stat().st_mode & 0o077):
        raise PermissionError(f"Use a private key file with mode 0600 at {path}")
    return require_shared_secret(path.read_bytes().strip())


def local_token(key_file=None):
    if key_file:
        return read_secret(key_file)
    if "QRS_LLAMA_API_TOKEN" in os.environ:
        return require_shared_secret(os.environ["QRS_LLAMA_API_TOKEN"])
    return read_secret(os.getenv("ROAD_KEY_FILE", DEFAULT_KEY))


def new_key(path, sealed=False):
    path = Path(path).expanduser()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    value = secrets.token_urlsafe(48).encode()
    if sealed:
        from cryptography.fernet import Fernet

        value = Fernet.generate_key()
    fd = os.open(path, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(value + b"\n")


def origin(url, *, sealed=False):
    url = url.rstrip("/")
    parts = urlsplit(url)
    if (
        not parts.hostname
        or parts.scheme not in ("http", "https")
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or parts.path
        or parts.port == 0
    ):
        raise ValueError("Expected a service origin with no credentials or path")
    if (
        not sealed
        and parts.scheme == "http"
        and parts.hostname not in ("localhost", "127.0.0.1", "::1", "llama-scanner")
    ):
        raise ValueError(
            "Plain HTTP for QRS is limited to loopback or its private service"
        )
    return url


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def post(url, data, headers, timeout, *, proxies=False):
    # Local requests must stay on this machine, even if a global proxy is set.
    handlers = [NoRedirect()]
    if not proxies:
        handlers.append(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        response = urllib.request.build_opener(*handlers).open(req, timeout=timeout)
    except urllib.error.HTTPError as error:
        response = error
    except OSError as error:
        raise RuntimeError(
            "Inference service unavailable. Check the server and connection."
        ) from error
    with response:
        body = response.read(65537)
        if len(body) > 65536:
            raise RuntimeError("Oversized server reply")
        return response.status, response.headers, body


def require_backend(info, expected):
    from weights import FILES

    kind = info.get("kind")
    if kind not in ("cpu", "llama") or info.get("ready") is not True:
        raise RuntimeError("Model is not ready")
    folder = "h200" if kind == "llama" else "cpu"
    if info.get("sha256") != FILES[folder + "/model.pt"][1] or info.get(
        "base_sha256"
    ) != (FILES["llama.bin"][1] if kind == "llama" else None):
        raise RuntimeError("Unexpected model fingerprint")
    if expected == "h200":
        if kind != "llama" or "H200" not in info.get("device", ""):
            raise RuntimeError("An H200 with the trained Llama checkpoint is required")
    elif expected not in ("any", kind):
        raise RuntimeError(f"Expected the {expected} model")
    return info


class Client:
    def __init__(self, url=None, token=None, expected="h200"):
        self.url = origin(url or os.getenv("QRS_LLAMA_API_URL", DEFAULT_ORIGIN))
        self.token = local_token() if token is None else require_shared_secret(token)
        self.expected = expected
        if expected in ("llama", "h200"):
            self.predict_many = self._scenarios

    def _scenarios(self, scenes, source="NAZA", progress=None):
        """Request one verified execution. The destination stays on this client."""
        from lattice import scenarios

        if scenes != scenarios() or source not in SOURCES:
            raise ValueError("Expected the 28 destination scenarios")
        request = {
            "source": source,
            "scenes_sha256": hashlib.sha256(encode(scenes)).hexdigest(),
        }
        _, message = self._call("/v1/scenarios", request)
        if (
            message.get("scenes_sha256") != request["scenes_sha256"]
            or len(message.get("results", ())) != len(scenes)
            or message.get("source") != source
        ):
            raise RuntimeError("Incomplete scenario response")
        if progress:
            progress(32, 32)
        return [
            dict(row, backend=message["backend"], inference=message["inference"])
            for row in message["results"]
        ]

    def _call(self, route, payload):
        body = encode(payload)
        headers = sign_request(self.token, body)
        headers["Content-Type"] = "application/json"
        status, meta, data = post(
            self.url + route, body, headers, 30 if route == "/v1/status" else 1800
        )
        if not verify_response(
            self.token,
            headers["X-QRS-Nonce"],
            data,
            meta.get("X-QRS-Response-Signature"),
        ):
            raise RuntimeError(
                "Could not authenticate the reply. Check the shared key and clocks."
            )
        result = decode(data)
        if status not in (200, 422):
            raise RuntimeError(result.get("error", "Inference unavailable"))
        require_backend(result.get("backend", {}), self.expected)
        return status, result

    def status(self):
        return self._call("/v1/status", {"check": "status"})[1]["backend"]

    def predict(self, payload, source=None):
        detected, scene = unpack(payload)
        source = source or detected
        if source not in ROUTES:
            raise ValueError("Choose NAZA or Roadscanner")
        body = scene if source == "NAZA" else {"scene": scene}
        status, result = self._call(ROUTES[source], body)
        label = result.get("label")
        if (
            result.get("source") != source
            or result.get("schema") != "qrs-risk-v1"
            or result.get("review_required") is not True
            or (status == 200 and label not in LABELS)
            or (status == 422 and (label is not None or not result.get("flags")))
        ):
            raise RuntimeError("Unexpected decision response")
        return result
