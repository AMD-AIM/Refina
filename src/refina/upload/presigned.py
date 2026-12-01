"""The ``presigned`` upload backend (docs/upload-contract.md).

Status and signing calls go to the report service with the bearer token. File
bodies go straight to the signed URLs with only the headers the service handed
out. A 412/403 from storage means the signature went stale: that one file is
signed again rather than retried as is. Signed URLs and the token never appear in
logs or exception text, only relative paths and status codes.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from .. import events, redact
from ..errors import CancelledError, UploadError
from ..rundir import MANIFEST, file_entries, sha256_file, write_results
from ..signals import Cancellation
from ..teacher.client import retry_after_seconds
from . import CANCEL_FILES, Uploader

logger = logging.getLogger(__name__)

_RESIGN_STATUSES = (403, 412)
# Files up to this size are read once at signing time, so a log that keeps growing
# still matches the size and digest that were signed.
SNAPSHOT_BYTES = 64 << 20


def _default_sleep(seconds: float) -> None:
    time.sleep(seconds)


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

    def _post(self, suffix: str, body: dict[str, Any], *, deadline: float | None) -> dict[str, Any]:
        path = self._run_path(suffix)
        what = f"POST {path}"
        headers = {"Authorization": f"Bearer {self._token}"}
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
        try:
            self._post("status", body, deadline=self._deadline(budget))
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
    ) -> None:
        """Sign and PUT ``paths``; a true ``stop()`` before a file raises CancelledError."""
        deadline = self._deadline(budget)
        entries, snapshots = self._entries(run_dir, paths)
        if not entries:
            return
        signed = self.sign(entries, deadline=deadline)
        for entry in entries:
            path = entry["path"]
            if stop is not None and stop():
                raise CancelledError(f"cancelled while uploading (before {path})")
            self._put(run_dir, entry, signed.get(path), deadline, snapshots.get(path))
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
