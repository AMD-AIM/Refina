"""A Harbor-like OCI registry on 127.0.0.1 for the model pull and push tests.

Pull: ``/service/token`` and ``GET`` manifests and blobs, all behind a bearer token.
Push: monolithic blob uploads (``POST`` then ``PUT ?digest=``) and ``PUT`` manifests.
``corrupt``, ``cut`` and ``drip`` name blob digests served wrong, cut off halfway or
a byte at a time; ``revoke_after`` expires the token partway through a pull.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from refina import harbor

TOKEN = "fake-registry-token-0123456789"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
REPO = "example/models"


def digest_of(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def model_manifest(
    files: dict[str, bytes], repo_id: str, commit: str = COMMIT, source: str = "hf"
) -> tuple[dict[str, Any], dict[str, bytes]]:
    layers, blobs = [], {}
    for path, data in files.items():
        digest = digest_of(data)
        blobs[digest] = data
        layers.append(
            {
                "mediaType": harbor.LAYER_TYPE,
                "digest": digest,
                "size": len(data),
                "annotations": {harbor.TITLE: path},
            }
        )
    blobs[harbor.EMPTY_CONFIG["digest"]] = b"{}"
    manifest = {
        "schemaVersion": 2,
        "mediaType": harbor.MANIFEST_TYPE,
        "artifactType": harbor.ARTIFACT_TYPE,
        "config": dict(harbor.EMPTY_CONFIG),
        "layers": layers,
        "annotations": {
            harbor.ANN_REPO: repo_id,
            harbor.ANN_REVISION: commit,
            harbor.ANN_SOURCE: source,
        },
    }
    return manifest, blobs


class FakeRegistry:
    def __init__(self, repo: str = REPO) -> None:
        self.repo = repo
        self.manifests: dict[str, bytes] = {}
        self.blobs: dict[str, bytes] = {}
        self.requests: list[dict[str, Any]] = []
        self.corrupt: set[str] = set()
        self.cut: set[str] = set()
        # Blob digest -> URL answered with a 307, like Harbor in front of object storage.
        self.redirect: dict[str, str] = {}
        self.token_reply: tuple[int, bytes] | None = None
        # After this many blob GETs the token handed out so far stops working.
        self.revoke_after: int | None = None
        # Revoke again on every later try, so even a fresh token is refused.
        self.revoke_repeat = False
        self.token = TOKEN
        self.blob_gets = 0
        # Blob digests sent a byte at a time, like a stalling proxy.
        self.drip: set[str] = set()
        # Like Harbor's push endpoint: GETs of manifests and blobs are denied.
        self.push_only = False
        self._uploads: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def add(self, tag: str, manifest: dict[str, Any], blobs: dict[str, bytes]) -> str:
        body = json.dumps(manifest).encode()
        self.manifests[tag] = body
        self.blobs.update(blobs)
        return digest_of(body)

    def paths(self) -> list[str]:
        return [r["path"] for r in self.requests]

    def start(self) -> str:
        registry = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                return None

            def _send(self, status: int, body: bytes = b"", headers: dict | None = None) -> None:
                self.send_response(status)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def _record(self) -> tuple[str, dict[str, list[str]]]:
                url = urlparse(self.path)
                with registry._lock:
                    registry.requests.append(
                        {
                            "method": self.command,
                            "path": url.path,
                            "query": url.query,
                            # Set only on absolute-form requests, i.e. ones sent to a proxy.
                            "proxied_to": url.netloc,
                            "auth": self.headers.get("Authorization", ""),
                            "accept": self.headers.get("Accept", ""),
                        }
                    )
                return url.path, parse_qs(url.query)

            def _authorized(self) -> bool:
                if self.command in {"POST", "PUT"} and self.headers.get("Cookie"):
                    # Harbor's CSRF check fires on writes that carry its session cookie.
                    self._send(403, b'{"errors":[{"code":"FORBIDDEN"}]}')
                    return False
                if self.headers.get("Authorization") == f"Bearer {registry.token}":
                    return True
                self._send(401, b'{"errors":[{"code":"UNAUTHORIZED"}]}')
                return False

            def _body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(length) if length else b""

            def do_GET(self) -> None:
                self._get(head=False)

            def do_HEAD(self) -> None:
                self._get(head=True)

            def _get(self, head: bool) -> None:
                path, _ = self._record()
                if path == "/service/token":
                    if registry.token_reply is not None:
                        status, body = registry.token_reply
                        self._send(status, body, {"Content-Type": "text/html"})
                    else:
                        # Harbor hands out a session cookie here.
                        cookie = {"Set-Cookie": "sid=s; Path=/"}
                        body = json.dumps({"token": registry.token}).encode()
                        self._send(200, body, cookie)
                    return
                prefix = f"/v2/{registry.repo}/"
                kind, _, ref = path[len(prefix) :].partition("/")
                if kind == "blobs" and registry.blob_gets == registry.revoke_after:
                    registry.token += "-renewed"
                    if not registry.revoke_repeat:
                        registry.revoke_after = None
                if not self._authorized():
                    return
                if not path.startswith(prefix):
                    self._send(404)
                    return
                if kind == "blobs" and not head:
                    registry.blob_gets += 1
                if kind == "tags" and ref == "list":
                    if not registry.manifests:
                        self._send(404, b'{"errors":[{"code":"NOT_FOUND"}]}')
                    else:
                        tags = {"name": registry.repo, "tags": sorted(registry.manifests)}
                        self._send(200, json.dumps(tags).encode())
                elif registry.push_only and not head:
                    self._send(403, b'{"errors":[{"code":"DENIED"}]}')
                elif kind == "manifests" and ref in registry.manifests:
                    body = registry.manifests[ref]
                    headers = {"Content-Type": harbor.MANIFEST_TYPE}
                    headers["Docker-Content-Digest"] = digest_of(body)
                    self._send(200, body, headers)
                elif kind == "blobs" and ref in registry.redirect:
                    self._send(307, b"", {"Location": registry.redirect[ref]})
                elif kind == "blobs" and ref in registry.blobs:
                    data = registry.blobs[ref]
                    if ref in registry.corrupt and not head:
                        data = bytes([data[0] ^ 1]) + data[1:]
                    if ref in registry.drip and not head:
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        try:
                            for byte in data:
                                self.wfile.write(bytes([byte]))
                                self.wfile.flush()
                                time.sleep(0.05)
                        except OSError:
                            pass
                        self.close_connection = True
                        return
                    if ref in registry.cut and not head:
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data[: len(data) // 2])
                        self.wfile.flush()
                        self.close_connection = True
                        return
                    self._send(200, data)
                else:
                    self._send(404, b'{"errors":[{"code":"MANIFEST_UNKNOWN"}]}')

            def do_POST(self) -> None:
                path, _ = self._record()
                self._body()
                if not self._authorized():
                    return
                if path == f"/v2/{registry.repo}/blobs/uploads/":
                    upload = f"u{len(registry._uploads)}"
                    registry._uploads[upload] = b""
                    location = f"/v2/{registry.repo}/blobs/uploads/{upload}?_state=x"
                    self._send(202, b"", {"Location": location})
                else:
                    self._send(404)

            def do_PUT(self) -> None:
                path, query = self._record()
                body = self._body()
                if not self._authorized():
                    return
                uploads = f"/v2/{registry.repo}/blobs/uploads/"
                manifests = f"/v2/{registry.repo}/manifests/"
                if path.startswith(uploads):
                    digest = query.get("digest", [""])[0]
                    if digest_of(body) != digest:
                        self._send(400, b'{"errors":[{"code":"DIGEST_INVALID"}]}')
                        return
                    registry.blobs[digest] = body
                    self._send(201, b"", {"Docker-Content-Digest": digest})
                elif path.startswith(manifests):
                    manifest = json.loads(body)
                    missing = [
                        d["digest"]
                        for d in [manifest["config"], *manifest["layers"]]
                        if d["digest"] not in registry.blobs
                    ]
                    if missing:
                        self._send(400, b'{"errors":[{"code":"MANIFEST_BLOB_UNKNOWN"}]}')
                        return
                    registry.manifests[path[len(manifests) :]] = body
                    self._send(201, b"", {"Docker-Content-Digest": digest_of(body)})
                else:
                    self._send(404)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
