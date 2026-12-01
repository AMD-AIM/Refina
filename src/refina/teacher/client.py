"""Minimal OpenAI-compatible chat client for API teachers.

Token Factory answers a busy model with HTTP 429, a ``retry-after`` header and a
``{"detail": {"error": {...}}}`` body, and that can last minutes. A 429 therefore
waits without using up the retry attempts, bounded by its own time budget, while
5xx and network errors back off exponentially for a fixed number of attempts.

Error messages carry the URL path and status only, never the API key.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, Final

import requests

from ..errors import (
    CancelledError,
    TeacherAuthError,
    TeacherModelError,
    TeacherRateLimitedError,
    TeacherUnavailableError,
)
from ..signals import Cancellation

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL: Final = "https://developer.amd.com.cn/radeon/api/v1"
DEFAULT_MODEL: Final = "DeepSeek-V4.1-Flash"
# Request errors that come from our own settings; retrying them cannot help.
_NOT_RETRIED: Final = (
    requests.exceptions.InvalidURL,
    requests.exceptions.InvalidSchema,
    requests.exceptions.MissingSchema,
    requests.exceptions.InvalidHeader,
)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5  # 5xx / timeout / connection errors only
    base_delay: float = 1.0
    max_delay: float = 60.0
    rate_limit_budget: float = 900.0  # total seconds one request may wait on 429
    timeout: float = 300.0

    def backoff(self, failures: int) -> float:
        return min(self.base_delay * 2 ** (failures - 1), self.max_delay)


@dataclass(frozen=True)
class ChatResult:
    content: str
    reasoning_content: str | None
    finish_reason: str | None
    usage: dict[str, float]
    attempts: int


class TeacherRequestError(Exception):
    def __init__(self, message: str, status: int | None, attempts: int) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.attempts = attempts


def retry_after_seconds(headers: Mapping[str, str], *, now: float | None = None) -> float | None:
    value = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, when.timestamp() - (time.time() if now is None else now))


def error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return (response.text or "")[:200]
    if isinstance(payload, dict):
        error = payload.get("error")
        detail = payload.get("detail")
        if isinstance(detail, dict) and isinstance(detail.get("error"), dict):
            error = detail["error"]
        if isinstance(error, dict):
            parts = [str(error[k]) for k in ("code", "message") if error.get(k)]
            if parts:
                return ": ".join(parts)
        if isinstance(detail, str):
            return detail
    return json.dumps(payload, ensure_ascii=False)[:200]


def is_text_model(entry: Mapping[str, Any]) -> bool:
    architecture = entry.get("architecture")
    modalities = (
        architecture.get("output_modalities") if isinstance(architecture, Mapping) else None
    )
    if modalities is None:
        modalities = entry.get("output_modalities")
    if modalities is None:
        return True
    return "text" in modalities


class TeacherClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        policy: RetryPolicy = RetryPolicy(),  # noqa: B008 - frozen dataclass
        sleep: Callable[[float], None] = time.sleep,
        cancellation: Cancellation | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.policy = policy
        self._api_key = api_key
        self._sleep = sleep
        self._cancellation = cancellation
        self._local = threading.local()

    def __repr__(self) -> str:
        return f"TeacherClient({self.base_url!r}, model={self.model!r})"

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._local.session = requests.Session()
        return session

    def _pause(self, delay: float) -> None:
        if self._cancellation is None:
            self._sleep(delay)
        elif self._cancellation.wait(delay):
            raise CancelledError("cancelled while waiting for the teacher")

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        rate_limit_budget: float | None = None,
    ) -> tuple[requests.Response, int]:
        policy = self.policy
        budget = policy.rate_limit_budget if rate_limit_budget is None else rate_limit_budget
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        url = self.base_url + path
        attempts = failures = rate_limited = 0
        waited = 0.0
        while True:
            attempts += 1
            try:
                response = self._session().request(
                    method, url, json=body, headers=headers, timeout=policy.timeout
                )
            except _NOT_RETRIED as exc:
                raise TeacherRequestError(
                    f"{method} {path}: {type(exc).__name__}", None, attempts
                ) from None
            except requests.RequestException as exc:
                failures += 1
                reason = type(exc).__name__
                if failures >= policy.max_attempts:
                    raise TeacherRequestError(
                        f"{method} {path} failed after {attempts} attempts: {reason}",
                        None,
                        attempts,
                    ) from None
                delay = policy.backoff(failures)
                logger.warning("%s %s: %s; retrying in %.0fs", method, path, reason, delay)
                self._pause(delay)
                continue
            status = response.status_code
            if status < 400:
                return response, attempts
            if status in (401, 403):
                raise TeacherAuthError(
                    f"teacher rejected the API key (HTTP {status} on {path}): "
                    f"{error_detail(response)}"
                )
            if status == 429:
                rate_limited += 1
                delay = retry_after_seconds(response.headers)
                if delay is None:
                    delay = policy.backoff(rate_limited)
                if waited + delay > budget:
                    raise TeacherRequestError(
                        f"{method} {path} still rate limited (HTTP 429) after waiting "
                        f"{waited:.0f}s: {error_detail(response)}",
                        status,
                        attempts,
                    )
                logger.info("%s %s: HTTP 429; waiting %.1fs", method, path, delay)
                self._pause(delay)
                waited += delay
                continue
            if status >= 500:
                failures += 1
                if failures >= policy.max_attempts:
                    raise TeacherRequestError(
                        f"{method} {path} -> HTTP {status} after {attempts} attempts: "
                        f"{error_detail(response)}",
                        status,
                        attempts,
                    )
                delay = policy.backoff(failures)
                logger.warning("%s %s: HTTP %s; retrying in %.0fs", method, path, status, delay)
                self._pause(delay)
                continue
            raise TeacherRequestError(
                f"{method} {path} -> HTTP {status}: {error_detail(response)}", status, attempts
            )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        rate_limit_budget: float | None = None,
        **params: Any,
    ) -> ChatResult:
        body = {"model": self.model, "messages": messages, **params}
        response, attempts = self._request(
            "POST", "/chat/completions", body, rate_limit_budget=rate_limit_budget
        )
        try:
            payload = response.json()
            choice = payload["choices"][0]
            message = choice.get("message") or {}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise TeacherRequestError(
                f"POST /chat/completions returned an unexpected body ({type(exc).__name__})",
                response.status_code,
                attempts,
            ) from None
        usage = payload.get("usage") or {}
        return ChatResult(
            content=message.get("content") or "",
            reasoning_content=message.get("reasoning_content"),
            finish_reason=choice.get("finish_reason"),
            usage={k: v for k, v in usage.items() if isinstance(v, int | float)},
            attempts=attempts,
        )

    def list_models(self, *, rate_limit_budget: float | None = None) -> list[dict[str, Any]]:
        response, _ = self._request("GET", "/models", rate_limit_budget=rate_limit_budget)
        try:
            data = response.json().get("data", [])
        except (ValueError, AttributeError):
            return []
        return [item for item in data if isinstance(item, dict)]

    def probe(self, *, budget: float = 120.0) -> None:
        """Fail fast on a bad key, an unknown or non-text model, or a saturated teacher."""
        try:
            models = self.list_models(rate_limit_budget=budget)
        except TeacherRequestError as exc:
            if exc.status == 429:
                raise TeacherRateLimitedError(
                    f"teacher {self.base_url} stayed rate limited for {budget:.0f}s: {exc}"
                ) from None
            raise TeacherUnavailableError(f"teacher {self.base_url} is not usable: {exc}") from None
        if models:
            entry = next((m for m in models if m.get("id") == self.model), None)
            if entry is None or not is_text_model(entry):
                text_models = [str(m.get("id")) for m in models if is_text_model(m)]
                reason = "is not served by" if entry is None else "does not produce text on"
                raise TeacherModelError(
                    f"teacher model {self.model!r} {reason} {self.base_url}; "
                    f"text models: {', '.join(text_models) or 'none'}"
                )
        try:
            self.chat([{"role": "user", "content": "ping"}], max_tokens=1, rate_limit_budget=budget)
        except TeacherRequestError as exc:
            if exc.status == 429:
                raise TeacherRateLimitedError(
                    f"teacher {self.model!r} stayed rate limited for {budget:.0f}s: {exc}"
                ) from None
            if exc.status == 402:
                raise TeacherRateLimitedError(
                    f"teacher quota exhausted for {self.model!r}: {exc}"
                ) from None
            if exc.status == 404:
                raise TeacherModelError(f"teacher model {self.model!r} not found: {exc}") from None
            raise TeacherUnavailableError(f"teacher {self.base_url} is not usable: {exc}") from None
        logger.info("teacher %s at %s answered the probe", self.model, self.base_url)
