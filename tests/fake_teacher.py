"""A scripted OpenAI-compatible teacher on 127.0.0.1 for client and engine tests.

Each path answers from a list of responses; the last one repeats once the list is
used up. A response is a dict (``status``, ``json``, ``body``, ``headers``,
``delay``) or a callable taking the request JSON and returning such a dict.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Response = dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]

DEFAULT_MODELS = [
    {"id": "DeepSeek-V4.1-Flash", "architecture": {"output_modalities": ["text"]}},
    {"id": "Clef", "architecture": {"output_modalities": ["decision"]}},
]


def chat_response(
    content: str,
    *,
    reasoning: str | None = None,
    finish_reason: str = "stop",
    usage: dict[str, float] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return {
        "status": 200,
        "json": {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": usage
            or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.001},
        },
    }


def echo_answer(body: dict[str, Any]) -> dict[str, Any]:
    """Answer ``"A:" + <last message>`` so tests can tell prompts apart."""
    messages = body.get("messages") or [{}]
    return chat_response("A:" + str(messages[-1].get("content", "")))


class FakeTeacher:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self._scripts: dict[str, list[Response]] = {
            "/models": [{"status": 200, "json": {"object": "list", "data": DEFAULT_MODELS}}],
            "/chat/completions": [echo_answer],
        }
        self._served: dict[str, int] = {}
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.delay = 0.0
        self._server: ThreadingHTTPServer | None = None

    def script(self, path: str, responses: list[Response]) -> None:
        with self._lock:
            self._scripts[path] = list(responses)
            self._served[path] = 0

    def chats(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["path"] == "/chat/completions"]

    def start(self) -> str:
        teacher = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # noqa: ANN401
                pass

            def do_GET(self) -> None:  # noqa: N802
                teacher._handle(self, None)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                teacher._handle(self, json.loads(raw or b"{}"))

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        ).start()
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def _next(self, path: str) -> Response | None:
        with self._lock:
            responses = self._scripts.get(path)
            if not responses:
                return None
            index = self._served.get(path, 0)
            self._served[path] = index + 1
            return responses[min(index, len(responses) - 1)]

    def _handle(self, handler: BaseHTTPRequestHandler, body: dict[str, Any] | None) -> None:
        path = handler.path.split("?", 1)[0]
        if path.startswith("/v1"):
            path = path[3:]
        with self._lock:
            self.requests.append(
                {
                    "method": handler.command,
                    "path": path,
                    "headers": dict(handler.headers.items()),
                    "json": body,
                }
            )
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            response = self._next(path)
            if callable(response):
                response = response(body or {})
            if response is None:
                response = {"status": 404, "json": {"error": {"message": f"no route {path}"}}}
            delay = float(response.get("delay", self.delay))
            if delay:
                time.sleep(delay)
            if "body" in response:
                payload = str(response["body"]).encode()
            else:
                payload = json.dumps(response.get("json", {})).encode()
            handler.send_response(int(response.get("status", 200)))
            for key, value in (response.get("headers") or {}).items():
                handler.send_header(key, str(value))
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(payload)))
            handler.end_headers()
            handler.wfile.write(payload)
        finally:
            with self._lock:
                self.in_flight -= 1
