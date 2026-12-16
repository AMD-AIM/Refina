"""The ``presigned`` upload backend (docs/upload-contract.md).

Status and signing calls go to the report service with the bearer token. File
bodies go straight to the signed URLs with only the headers the service handed
out. A 412/403 from storage means the signature went stale: that one file is
signed again rather than retried as is. Signed URLs and the token never appear in
logs or exception text, only relative paths and status codes.

Stage progress and ``refina`` log lines are sent from background threads, one
attempt each: a slow or refusing service loses updates, never time.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from .. import events, redact
from ..errors import CancelledError, UploadError
from ..rundir import LOG_FORMAT, MANIFEST, file_entries, sha256_file, write_results
from ..signals import Cancellation
from ..teacher.client import retry_after_seconds
from . import CANCEL_FILES, Uploader

logger = logging.getLogger(__name__)
# Never forwarded to the service, or a failing batch would keep logging about itself.
_logs_logger = logging.getLogger("refina.upload.logs")

_RESIGN_STATUSES = (403, 412)
# Files up to this size are read once at signing time, so a log that keeps growing
# still matches the size and digest that were signed.
SNAPSHOT_BYTES = 64 << 20
# Least seconds between two progress statuses; a stage's final one is always sent.
PROGRESS_INTERVAL = 5.0
# Longest a log line waits for its batch.
LOG_INTERVAL = 2.0
# Per request for a progress status or a log batch.
BACKGROUND_TIMEOUT = 5.0
# Last chance for queued log lines when the run closes.
CLOSE_BUDGET = 2.0
# The service refuses larger batches with 413 and truncates longer lines.
LOG_BATCH_LINES = 200
LOG_BATCH_BYTES = 64 << 10
LOG_LINE_CHARS = 2000
# Lines held while the service is slow; the oldest go first.
LOG_BACKLOG = 10_000
_SIGNED_QUERY = re.compile(r"(https?://[^\s?#]+)\?\S*")


def _default_sleep(seconds: float) -> None:
    time.sleep(seconds)


class _ProgressSender:
    """Posts the newest progress status from a thread; a slow service only drops updates."""

    def __init__(self, post: Callable[[dict[str, Any]], str | None]) -> None:
        self._post = post
        self._cond = threading.Condition()
        self._pending: dict[str, Any] | None = None
        self._busy = False
        self._closed = False
        self._failing = False
        self._thread: threading.Thread | None = None

    def offer(self, body: dict[str, Any]) -> None:
        with self._cond:
            if self._closed:
                return
            self._pending = body
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="refina-progress", daemon=True
                )
                self._thread.start()
            self._cond.notify_all()

    def drain(self, timeout: float) -> None:
        """Let a queued update go out before the caller's status, waiting at most ``timeout``."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._pending is None and not self._busy, timeout):
                self._pending = None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._pending = None
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._closed or self._pending is not None)
                if self._pending is None:
                    return
                body, self._pending = self._pending, None
                self._busy = True
            outcome = self._post(body)
            if outcome and not self._failing:
                logger.warning("progress status not reported (%s); not retried", outcome)
            self._failing = outcome is not None
            with self._cond:
                self._busy = False
                self._cond.notify_all()


class _LogShipper(logging.Handler):
    """Batches log lines for ``/logs`` and posts them from a thread; failed batches are dropped."""

    def __init__(
        self, post: Callable[[dict[str, Any]], str | None], wall: Callable[[], float] = time.time
    ) -> None:
        super().__init__()
        self.setFormatter(logging.Formatter(LOG_FORMAT))
        self.addFilter(lambda record: record.name != _logs_logger.name)
        self.addFilter(redact.SecretFilter())
        self._post = post
        self._wall = wall
        self._cond = threading.Condition()
        self._lines: deque[str] = deque()
        self._bytes = 0
        self._seq = 0
        self._last_post = float("-inf")
        self._busy = self._flushing = self._closed = self._failing = False
        threading.Thread(target=self._run, name="refina-logs", daemon=True).start()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = _SIGNED_QUERY.sub(r"\1?***", self.format(record))
        except Exception:  # noqa: BLE001 - logging must not raise
            self.handleError(record)
            return
        with self._cond:
            if self._closed:
                return
            for line in text.splitlines() or [""]:
                line = line[:LOG_LINE_CHARS]
                if len(self._lines) >= LOG_BACKLOG:
                    self._bytes -= len(self._lines.popleft().encode())
                self._lines.append(line)
                self._bytes += len(line.encode())
            if self._full():
                self._cond.notify_all()

    def drain(self, budget: float) -> None:
        """Send every queued line now, waiting at most ``budget`` seconds."""
        with self._cond:
            self._flushing = True
            self._cond.notify_all()
            self._cond.wait_for(lambda: not self._lines and not self._busy, budget)
            self._flushing = False

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._lines.clear()
            self._bytes = 0
            self._cond.notify_all()
        super().close()

    def _full(self) -> bool:
        return len(self._lines) >= LOG_BATCH_LINES or self._bytes >= LOG_BATCH_BYTES

    def _take(self) -> list[str]:
        batch: list[str] = []
        size = 0
        while self._lines and len(batch) < LOG_BATCH_LINES:
            line_bytes = len(self._lines[0].encode())
            if batch and size + line_bytes > LOG_BATCH_BYTES:
                break
            batch.append(self._lines.popleft())
            size += line_bytes
        self._bytes -= size
        return batch

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(
                    lambda: self._closed or self._full() or (self._flushing and self._lines),
                    LOG_INTERVAL,
                )
                # Full batches wait too, so steady logging stays under the service's /logs limit.
                gap = self._last_post + LOG_INTERVAL - time.monotonic()
                if gap > 0:
                    self._cond.wait_for(
                        lambda: self._closed or (self._flushing and self._lines), gap
                    )
                if self._closed:
                    return
                batch = self._take()
                if not batch:
                    continue
                self._busy = True
                self._last_post = time.monotonic()
            # Above the last seq even after a restart, which starts counting again.
            self._seq = max(self._seq + 1, int(self._wall()))
            outcome = self._post({"seq": self._seq, "lines": batch})
            if outcome and not self._failing:
                _logs_logger.warning(
                    "log batch %d dropped (%s); later batches are still sent", self._seq, outcome
                )
            self._failing = outcome is not None
            with self._cond:
                self._busy = False
                self._cond.notify_all()


class PresignedUploader:
    def __init__(
        self,
        base_url: str,
        token: str,
        run_id: str,
        *,
        max_attempts: int = 5,
        base_delay: float = 1.0,
        max_delay: float = 30.0,
        max_resign: int = 3,
        timeout: float = 60.0,
        sleep: Callable[[float], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        redact.register(token)
        self.base_url = base_url.rstrip("/")
        self.run_id = run_id
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.max_resign = max_resign
        self.timeout = timeout
        self._token = token
        self._sleep = sleep or _default_sleep
        self._clock = clock
        self._local = threading.local()
        self._last_status = float("-inf")
        self._progress = _ProgressSender(lambda body: self._post_once("status", body))
        self._logs: _LogShipper | None = None

    def __repr__(self) -> str:
        return f"PresignedUploader({self.base_url!r}, run_id={self.run_id!r})"

    # -- plumbing ----------------------------------------------------------------

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._local.session = requests.Session()
        return session

    def _deadline(self, budget: float | None) -> float | None:
        return None if budget is None else self._clock() + budget

    def _request_timeout(self, deadline: float | None, what: str) -> float:
        if deadline is None:
            return self.timeout
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise UploadError(f"{what}: upload time budget used up")
        return min(self.timeout, remaining)

    def _wait(self, delay: float, deadline: float | None, what: str) -> None:
        if deadline is not None and self._clock() + delay > deadline:
            raise UploadError(f"{what}: upload time budget used up")
        self._sleep(delay)

    def _backoff(self, failures: int) -> float:
        return min(self.base_delay * 2 ** (failures - 1), self.max_delay)

    def _run_path(self, suffix: str) -> str:
        return f"/runs/{quote(self.run_id, safe='')}/{suffix}"

    def _auth(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"}

    def _post_once(self, suffix: str, body: dict[str, Any]) -> str | None:
        """A single best-effort POST; returns what went wrong, or None."""
        try:
            response = self._session().post(
                self.base_url + self._run_path(suffix),
                json=body,
                headers=self._auth(),
                timeout=BACKGROUND_TIMEOUT,
            )
        except Exception as exc:  # noqa: BLE001 - background reporting must not die
            return type(exc).__name__
        return None if response.status_code < 300 else f"HTTP {response.status_code}"

    def _post(self, suffix: str, body: dict[str, Any], *, deadline: float | None) -> dict[str, Any]:
        path = self._run_path(suffix)
        what = f"POST {path}"
        headers = self._auth()
        attempts = failures = 0
        while True:
            attempts += 1
            timeout = self._request_timeout(deadline, what)
            try:
                response = self._session().post(
                    self.base_url + path, json=body, headers=headers, timeout=timeout
                )
            except requests.RequestException as exc:
                outcome: str = type(exc).__name__
                failures += 1
                delay = self._backoff(failures)
            else:
                status = response.status_code
                if status < 300:
                    try:
                        payload = response.json()
                    except ValueError:
                        payload = {}
                    return payload if isinstance(payload, dict) else {}
                outcome = f"HTTP {status}"
                if status == 429:
                    delay = retry_after_seconds(response.headers) or self._backoff(attempts)
                elif status >= 500:
                    failures += 1
                    delay = self._backoff(failures)
                else:
                    raise UploadError(f"{what} -> {outcome}")
            if attempts >= self.max_attempts:
                raise UploadError(f"{what} failed after {attempts} attempts (last: {outcome})")
            logger.warning("%s -> %s; retrying in %.0fs", what, outcome, delay)
            self._wait(delay, deadline, what)

    def _entries(
        self, run_dir: Path, paths: Iterable[str] | None
    ) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
        only = None if paths is None else list(paths)
        files = [entry["path"] for entry in file_entries(run_dir, only=only)]
        if (only is None or MANIFEST in only) and (run_dir / MANIFEST).is_file():
            files.append(MANIFEST)
        entries: list[dict[str, Any]] = []
        snapshots: dict[str, bytes] = {}
        for path in files:
            source = run_dir / path
            if source.stat().st_size <= SNAPSHOT_BYTES:
                data = snapshots[path] = source.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                entries.append({"path": path, "size": len(data), "sha256": digest})
            else:
                size = source.stat().st_size
                entries.append({"path": path, "size": size, "sha256": sha256_file(source)})
        return entries, snapshots

    def _put(
        self,
        run_dir: Path,
        entry: dict[str, Any],
        target: dict[str, Any] | None,
        deadline: float | None,
        snapshot: bytes | None,
    ) -> None:
        path = entry["path"]
        what = f"PUT {path}"
        resigns = failures = 0
        while True:
            if target is None or not target.get("url"):
                raise UploadError(f"the upload service did not sign {path}")
            timeout = self._request_timeout(deadline, what)
            status: int | None = None
            retry_after: float | None = None
            try:
                headers = dict(target.get("headers") or {})
                if snapshot is not None:
                    response = self._session().put(
                        target["url"], data=snapshot, headers=headers, timeout=timeout
                    )
                else:
                    with (run_dir / path).open("rb") as body:
                        response = self._session().put(
                            target["url"], data=body, headers=headers, timeout=timeout
                        )
                status = response.status_code
                outcome = f"HTTP {status}"
                retry_after = retry_after_seconds(response.headers)
            except requests.RequestException as exc:
                outcome = type(exc).__name__
            if status is not None and status < 300:
                logger.info("%s -> %s", what, status)
                return
            if status in _RESIGN_STATUSES:
                if resigns >= self.max_resign:
                    raise UploadError(f"{what} -> {outcome} after {resigns} re-signs")
                resigns += 1
                logger.warning(
                    "%s -> %s; signing again (%d/%d)", what, status, resigns, self.max_resign
                )
                target = self.sign([entry], deadline=deadline).get(path)
                continue
            if status is not None and status != 429 and status < 500:
                raise UploadError(f"{what} -> {outcome}")
            failures += 1
            if failures >= self.max_attempts:
                raise UploadError(f"{what} failed after {failures} attempts (last: {outcome})")
            delay = retry_after if status == 429 and retry_after else self._backoff(failures)
            logger.warning("%s -> %s; retrying in %.0fs", what, outcome, delay)
            self._wait(delay, deadline, what)

    # -- Uploader ----------------------------------------------------------------

    def start(self) -> None:
        if self._logs is None:
            self._logs = _LogShipper(lambda body: self._post_once("logs", body))
            logging.getLogger("refina").addHandler(self._logs)

    def flush_logs(self, budget: float) -> None:
        if self._logs is not None:
            self._logs.drain(budget)

    def close(self) -> None:
        self._progress.close()
        if self._logs is not None:
            logging.getLogger("refina").removeHandler(self._logs)
            self._logs.drain(CLOSE_BUDGET)
            self._logs.close()
            self._logs = None

    def progress(self, stage: str, progress: dict[str, Any], *, final: bool = False) -> None:
        now = self._clock()
        if not final and now - self._last_status < PROGRESS_INTERVAL:
            return
        self._last_status = now
        self._progress.offer({"state": "running", "stage": stage, "progress": progress})

    def sign(
        self, entries: list[dict[str, Any]], *, deadline: float | None = None
    ) -> dict[str, dict[str, Any]]:
        payload = self._post("uploads", {"files": entries}, deadline=deadline)
        signed = {}
        for item in payload.get("uploads") or []:
            if isinstance(item, dict) and item.get("path"):
                signed[item["path"]] = item
        return signed

    def status(
        self,
        state: str,
        payload: dict[str, Any],
        *,
        required: bool = False,
        budget: float | None = None,
    ) -> None:
        body = {"state": state, **payload}
        body.setdefault("stage", events.current_stage())
        deadline = self._deadline(budget)
        wait = min(BACKGROUND_TIMEOUT, budget or BACKGROUND_TIMEOUT)
        # A cancellation has its own budget and does not wait for progress.
        self._progress.drain(0.0 if state == "cancelled" else wait)
        self._last_status = self._clock()
        try:
            self._post("status", body, deadline=deadline)
        except UploadError as exc:
            if required:
                raise
            logger.warning("status %r not reported: %s", state, exc.message)

    def upload(
        self,
        run_dir: Path,
        paths: Iterable[str] | None = None,
        *,
        budget: float | None = None,
        stop: Callable[[], bool] | None = None,
        on_file: Callable[[dict[str, int]], None] | None = None,
    ) -> None:
        """Sign and PUT ``paths``; a true ``stop()`` before a file raises CancelledError.

        ``on_file`` gets the running totals after each file.
        """
        deadline = self._deadline(budget)
        entries, snapshots = self._entries(run_dir, paths)
        if not entries:
            return
        signed = self.sign(entries, deadline=deadline)
        bytes_total = sum(entry["size"] for entry in entries)
        bytes_done = 0
        for done, entry in enumerate(entries, 1):
            path = entry["path"]
            if stop is not None and stop():
                raise CancelledError(f"cancelled while uploading (before {path})")
            self._put(run_dir, entry, signed.get(path), deadline, snapshots.get(path))
            bytes_done += entry["size"]
            if on_file is not None:
                on_file(
                    {
                        "done": done,
                        "total": len(entries),
                        "bytes_done": bytes_done,
                        "bytes_total": bytes_total,
                    }
                )
        logger.info("uploaded %d files", len(entries))

    def complete(self, paths: list[str], *, budget: float | None = None) -> None:
        self._post("uploads/complete", {"files": paths}, deadline=self._deadline(budget))


class CancelReporter(threading.Thread):
    """On a stop signal, tell the service right away instead of after the trainer winds down."""

    def __init__(
        self,
        cancellation: Cancellation,
        uploader: Uploader,
        run_dir: Path,
        results: Callable[[], dict[str, Any]],
        budget: float,
    ) -> None:
        super().__init__(name="refina-cancel-reporter", daemon=True)
        self.cancellation = cancellation
        self.uploader = uploader
        self.run_dir = run_dir
        self.results = results
        self.budget = budget
        self._finished = threading.Event()

    def stop(self) -> None:
        self._finished.set()

    def run(self) -> None:
        while not self.cancellation.wait(0.2):
            if self._finished.is_set():
                return
        started = time.monotonic()
        try:
            results = self.results()
            write_results(self.run_dir, results)
            self.uploader.upload(self.run_dir, CANCEL_FILES, budget=self.budget)
            remaining = max(self.budget - (time.monotonic() - started), 0.01)
            self.uploader.status("cancelled", {"results": results}, required=True, budget=remaining)
        except Exception as exc:  # noqa: BLE001 - reporting must never mask the stop
            logger.warning("could not report the cancellation in time: %s", exc)


def start_cancel_reporter(
    cancellation: Cancellation,
    uploader: Uploader,
    run_dir: Path,
    results: Callable[[], dict[str, Any]],
    *,
    budget: float = 4.0,
) -> CancelReporter:
    reporter = CancelReporter(cancellation, uploader, run_dir, results, budget)
    reporter.start()
    return reporter
