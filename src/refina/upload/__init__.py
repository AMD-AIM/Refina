"""Where a finished (or failed) run directory goes, chosen with ``--upload``.

``none`` keeps everything local. ``presigned`` follows docs/upload-contract.md:
report status to ``--report-url`` and PUT each file to a URL the service signs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Final, Protocol

from ..errors import UsageError

FAILURE_FILES: Final = ("results.json", "train.log", "config.resolved.yaml", "manifest.json")
CANCEL_FILES: Final = ("results.json", "train.log")
BACKENDS: Final = ("none", "presigned")


class Uploader(Protocol):
    def status(
        self,
        state: str,
        payload: dict[str, Any],
        *,
        required: bool = False,
        budget: float | None = None,
    ) -> None: ...

    def upload(
        self,
        run_dir: Path,
        paths: Iterable[str] | None = None,
        *,
        budget: float | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> None: ...

    def complete(self, paths: list[str], *, budget: float | None = None) -> None: ...


class NoneUploader:
    def status(
        self,
        state: str,
        payload: dict[str, Any],
        *,
        required: bool = False,
        budget: float | None = None,
    ) -> None:
        return None

    def upload(
        self,
        run_dir: Path,
        paths: Iterable[str] | None = None,
        *,
        budget: float | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> None:
        return None

    def complete(self, paths: list[str], *, budget: float | None = None) -> None:
        return None


def make_uploader(backend: str | None, url: str | None, token: str | None, run_id: str) -> Uploader:
    choice = (backend or ("presigned" if url else "none")).lower()
    if choice == "none":
        return NoneUploader()
    if choice != "presigned":
        raise UsageError(f"unknown --upload backend {backend!r}; expected one of {BACKENDS}")
    if not url or not token:
        raise UsageError("--upload presigned needs REFINA_REPORT_URL and REFINA_REPORT_TOKEN")
    from .presigned import PresignedUploader

    return PresignedUploader(url, token, run_id)
