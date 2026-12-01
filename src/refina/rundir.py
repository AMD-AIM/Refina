"""The run directory ``<runs>/<project>/<name>/`` and the bookkeeping files in it."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Final

from .config import dump_yaml
from .redact import MASK, SecretFilter
from .utils import atomic_write_json

RESOLVED_CONFIG: Final = "config.resolved.yaml"
RESULTS: Final = "results.json"
MANIFEST: Final = "manifest.json"
TRAIN_LOG: Final = "train.log"
# Intermediate trainer state: resumable locally, uploaded only on request.
UNLISTED_DIRS: Final = ("checkpoints",)

SECRET_KEY = re.compile(r"(api_key|token|secret|password)", re.IGNORECASE)

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def default_runs_root(env: Mapping[str, str], *, workspace: Path = Path("/workspace")) -> Path:
    if env.get("REFINA_RUNS_DIR"):
        return Path(env["REFINA_RUNS_DIR"])
    if workspace.is_dir() and os.access(workspace, os.W_OK):
        return workspace / "runs"
    return Path.cwd() / "runs"


def scrub_secrets(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: (MASK if SECRET_KEY.search(str(key)) and item is not None else scrub_secrets(item))
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [scrub_secrets(item) for item in value]
    return value


def write_resolved_config(run_dir: Path, params: dict[str, Any], config: dict[str, Any]) -> Path:
    payload = {"params": scrub_secrets(params), "config": scrub_secrets(config)}
    return dump_yaml(run_dir / RESOLVED_CONFIG, payload)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_entries(run_dir: Path, *, only: Iterable[str] | None = None) -> list[dict[str, Any]]:
    roots = [run_dir] if only is None else [run_dir / item for item in only]
    files: set[Path] = set()
    for root in roots:
        if root.is_file():
            files.add(root)
        elif root.is_dir():
            files.update(p for p in root.rglob("*") if p.is_file())
    entries = []
    for path in files:
        relative = path.relative_to(run_dir).as_posix()
        if relative == MANIFEST:
            continue
        entries.append({"path": relative, "size": path.stat().st_size, "sha256": sha256_file(path)})
    return sorted(entries, key=lambda entry: entry["path"])


def write_manifest(run_dir: Path) -> list[dict[str, Any]]:
    entries = [
        entry
        for entry in file_entries(run_dir)
        if entry["path"].split("/", 1)[0] not in UNLISTED_DIRS
    ]
    atomic_write_json(run_dir / MANIFEST, {"files": entries})
    return entries


def write_results(run_dir: Path, results: dict[str, Any]) -> Path:
    path = run_dir / RESULTS
    atomic_write_json(path, results)
    return path


def attach_log(run_dir: Path) -> logging.Handler:
    """Copy everything the ``refina`` logger prints into ``train.log``, secrets masked."""
    run_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(run_dir / TRAIN_LOG, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.addFilter(SecretFilter())
    logging.getLogger("refina").addHandler(handler)
    return handler
