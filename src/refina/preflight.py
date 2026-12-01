"""Cheap checks that run before the expensive part of a run.

Everything here is CPU-only and takes seconds. The point is to fail a
misconfigured run immediately instead of after a few minutes of weight loading —
which is exactly how a mistyped hyper-parameter name used to waste half a minute
per attempt.
"""

from __future__ import annotations

import difflib
import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .catalog import model_error_hint
from .errors import ConfigError, PreflightError, TeacherUnavailableError
from .utils import HTTP_TIMEOUT, ensure_dir, free_bytes, http_session

logger = logging.getLogger(__name__)

MIN_FREE_BYTES = 1 << 30


def check_writable(path: Path, role: str) -> None:
    try:
        ensure_dir(path)
        probe = path / f".refina-write-probe-{os.getpid()}"
        probe.touch()
        probe.unlink()
    except OSError as exc:
        raise PreflightError(f"{role} {path} is not writable: {exc}") from exc


def check_space(path: Path) -> None:
    available = free_bytes(path)
    if available < MIN_FREE_BYTES:
        raise PreflightError(f"only {available / 1e9:.2f} GB free under {path}; refusing to start")
    logger.info("disk: %.1f GB free under %s", available / 1e9, path)


def check_weights(path: Path, role: str) -> None:
    if not path.exists():
        raise PreflightError(f"{role} weights path does not exist: {path}{model_error_hint()}")
    if path.is_dir() and not any(path.iterdir()):
        raise PreflightError(f"{role} weights directory is empty: {path}")
    logger.info("%s weights: %s", role, path)


def check_teacher_endpoint(base_url: str, model_id: str | None, api_key: str | None) -> None:
    """Verify the teacher service answers before generating anything."""
    url = base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        resp = http_session().get(url, headers=headers, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:  # noqa: BLE001 - any failure means "teacher is down"
        raise TeacherUnavailableError(f"teacher endpoint {url} is not reachable: {exc}") from exc

    served = [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]
    logger.info("teacher %s is up, serving: %s", base_url, served or "unknown")
    if model_id and served and model_id not in served:
        logger.warning("teacher does not serve model_id %r; available: %s", model_id, served)


def check_arg_names(
    section: dict[str, Any],
    valid: Iterable[str],
    *,
    label: str,
    config_key: str,
) -> None:
    """Reject unknown framework hyper-parameter names, suggesting close matches.

    Framework argument names drift between versions (ms-swift renamed
    ``train_type`` to ``tuner_type``), and the frameworks themselves only notice
    after loading the model. Checking the names against the real argument class
    costs milliseconds.
    """
    known = set(valid)
    if not known:
        logger.debug("no argument list available for %s; skipping name check", label)
        return
    unknown = sorted(k for k in section if k not in known)
    if not unknown:
        return
    lines = []
    for key in unknown:
        close = difflib.get_close_matches(key, known, n=3, cutoff=0.6)
        hint = f" (did you mean: {', '.join(close)}?)" if close else ""
        lines.append(f"  {config_key}.{key}{hint}")
    raise ConfigError(f"{label} does not accept these config keys:\n" + "\n".join(lines))


def swift_arg_names() -> set[str]:
    """Field names accepted by the installed ms-swift ``sft`` arguments class."""
    try:
        import dataclasses

        from swift.arguments import SftArguments
    except ImportError:
        return set()
    return {f.name for f in dataclasses.fields(SftArguments)}


def trl_arg_names() -> set[str]:
    """Field names accepted by the installed TRL ``DistillationConfig``."""
    try:
        import dataclasses

        from trl import DistillationConfig
    except ImportError:
        return set()
    return {f.name for f in dataclasses.fields(DistillationConfig)}


def estimate_training_bytes(weight_bytes: int, *, lora: bool) -> int:
    """Rough single-GPU training footprint: weights, grads/optimizer state, plus activations.

    LoRA keeps the frozen weights plus a small adapter; full tuning in bf16 with
    AdamW needs about five times the weights.
    """
    return int(weight_bytes * (1.25 if lora else 5)) + (4 << 30)


def _weight_bytes(student: Path) -> int:
    if student.is_file():
        return student.stat().st_size
    return sum(
        p.stat().st_size
        for pattern in ("*.safetensors", "*.bin", "*.pt")
        for p in student.rglob(pattern)
        if p.is_file()
    )


def check_student_fits(student: Path, *, lora: bool, device_bytes: int | None) -> None:
    if device_bytes is None:
        logger.info("no GPU memory size available; skipping the student fit check")
        return
    weights = _weight_bytes(student)
    need = estimate_training_bytes(weights, lora=lora)
    logger.info(
        "student %.1f GB of weights, ~%.1f GiB to train (%s) on a %.1f GiB GPU",
        weights / 1e9,
        need / 2**30,
        "LoRA" if lora else "full",
        device_bytes / 2**30,
    )
    if need > 0.95 * device_bytes:
        hint = "use a smaller student" if lora else "keep LoRA on (--lora-enabled)"
        raise PreflightError(
            f"student needs ~{need / 2**30:.1f} GiB to train ({'LoRA' if lora else 'full'}) "
            f"but the GPU has {device_bytes / 2**30:.1f} GiB; {hint}"
        )


def gpu_total_bytes() -> int | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.get_device_properties(0).total_memory)
