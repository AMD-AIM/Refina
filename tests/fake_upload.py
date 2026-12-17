"""Local stand-in for the run status / presigned upload service in docs/upload-contract.md.

Importable for unit tests, or runnable on its own for an end-to-end check::

    python tests/fake_upload.py --port 8765 --root /tmp/uploads --fail-put-once adapter/x
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_RUN = re.compile(r"^/runs/(?P<run>[^/]+)/(?P<action>status|logs|uploads|uploads/complete)$")
_PUT = re.compile(r"^/put/(?P<n>\d+)/(?P<path>.+)$")


class FakeUploadServer:
    def __init__(self, root: Path, *, log: Callable[[str], None] | None = None) -> None:
        self.root = Path(root)
        self.log = log or (lambda line: None)
        self.statuses: list[dict[str, Any]] = []
        self.signs: list[dict[str, Any]] = []
        self.puts: list[dict[str, Any]] = []
        self.completes: list[dict[str, Any]] = []
        self.posts: list[dict[str, Any]] = []
        self.logs: list[dict[str, Any]] = []
        self.signed_urls: list[str] = []
        self.fail_put_once: set[str] = set()
        self.fail_put_always: set[str] = set()
        self.expire_once: set[str] = set()
        self.status_responses: list[dict[str, Any]] = []
        self.fail_status: int | None = None
        self.fail_status_states: set[str] | None = None
        self.fail_logs: dict[str, Any] | None = None
        self.delay = 0.0
        self.logs_delay = 0.0
        self.on_put: Callable[[str], None] | None = None
        self._counter = 0
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self.base_url = ""

    # -- views used by tests -------------------------------------------------

    def states(self) -> list[str]:
        return [s["json"]["state"] for s in self.statuses]

    def progress(self, stage: str) -> list[dict[str, Any]]:
        return [
            s["json"]["progress"]
            for s in self.statuses
            if s["json"].get("stage") == stage and "progress" in s["json"]
        ]

    def log_lines(self) -> list[str]:
        return [line for batch in self.logs for line in batch["json"]["lines"]]

    def signed_paths(self) -> list[str]:
        return [entry["path"] for call in self.signs for entry in call["files"]]

    def stored(self) -> dict[str, str]:
        return {
            p.relative_to(self.root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in self.root.rglob("*")
            if p.is_file()
        }

    # -- server ----------------------------------------------------------------

    def start(self, port: int = 0) -> str:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # noqa: ANN401
                pass

            def _body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(length) if length else b""

            def do_POST(self) -> None:  # noqa: N802
                server._post(self, self._body())

            def do_PUT(self) -> None:  # noqa: N802
                server._put(self, self._body())

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._server.daemon_threads = True
        threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        ).start()
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        return self.base_url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def _reply(self, handler: BaseHTTPRequestHandler, status: int, payload: Any = None, **headers):
        body = json.dumps(payload if payload is not None else {}).encode()
        handler.send_response(status)
        for key, value in headers.items():
            handler.send_header(key.replace("_", "-"), str(value))
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _post(self, handler: BaseHTTPRequestHandler, raw: bytes) -> None:
        if self.delay:
            time.sleep(self.delay)
        match = _RUN.match(handler.path)
        if not match:
            self._reply(handler, 404)
            return
        body = json.loads(raw or b"{}")
        record = {"run_id": match["run"], "headers": dict(handler.headers.items()), "json": body}
        action = match["action"]
        with self._lock:
            self.posts.append({**record, "action": action})
        if action == "logs":
            if self.logs_delay:
                time.sleep(self.logs_delay)
            scripted = self.fail_logs
            if scripted is not None:
                self._reply(handler, scripted["status"], {}, **scripted.get("headers", {}))
                return
            with self._lock:
                self.logs.append(record)
            self._reply(handler, 200, {"ok": True})
        elif action == "status":
            with self._lock:
                scripted = self.status_responses.pop(0) if self.status_responses else None
            states = self.fail_status_states
            if (
                scripted is None
                and self.fail_status
                and (states is None or body["state"] in states)
            ):
                scripted = {"status": self.fail_status}
            if scripted is not None:
                self.log(f"status {body.get('state')} -> {scripted['status']}")
                self._reply(handler, scripted["status"], {}, **scripted.get("headers", {}))
                return
            with self._lock:
                self.statuses.append(record)
            self.log(f"status {body.get('state')} stage={body.get('stage')}")
            self._reply(handler, 200, {"ok": True})
        elif action == "uploads":
            uploads = []
            with self._lock:
                self.signs.append({"run_id": match["run"], "files": body["files"]})
                for entry in body["files"]:
                    self._counter += 1
                    n = self._counter
                    url = f"{self.base_url}/put/{n}/{entry['path']}?X-Amz-Signature=fake{n}"
                    self.signed_urls.append(url)
                    uploads.append(
                        {
                            "path": entry["path"],
                            "url": url,
                            "headers": {"x-fake-sha256": entry["sha256"]},
                        }
                    )
                    self.log(f"sign {entry['path']} #{n}")
            self._reply(handler, 200, {"uploads": uploads})
        else:
            with self._lock:
                self.completes.append(record)
            self.log(f"complete {len(body.get('files', []))} files")
            self._reply(handler, 200, {"ok": True})

    def _put(self, handler: BaseHTTPRequestHandler, raw: bytes) -> None:
        if self.delay:
            time.sleep(self.delay)
        match = _PUT.match(handler.path.split("?", 1)[0])
        if not match:
            self._reply(handler, 404)
            return
        path = match["path"]
        headers = dict(handler.headers.items())
        with self._lock:
            self.puts.append({"path": path, "n": int(match["n"]), "headers": headers})
        if self.on_put is not None:
            self.on_put(path)
        with self._lock:
            status = 200
            if path in self.fail_put_always:
                status = 412
            elif path in self.fail_put_once:
                self.fail_put_once.discard(path)
                status = 412
            elif path in self.expire_once:
                self.expire_once.discard(path)
                status = 403
        if status == 200 and headers.get("x-fake-sha256") != hashlib.sha256(raw).hexdigest():
            status = 400
        self.log(f"put {path} #{match['n']} -> {status}")
        if status != 200:
            self._reply(handler, status, {"error": "rejected"})
            return
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        self._reply(handler, 200, {})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fail-put-once", action="append", default=[])
    args = parser.parse_args()
    server = FakeUploadServer(args.root, log=lambda line: print(line, flush=True))
    server.fail_put_once.update(args.fail_put_once)
    print(f"listening on {server.start(args.port)}", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
