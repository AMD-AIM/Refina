"""Pull ``hf://`` models from an in-cluster OCI registry before the Hub.

The artifact format is in docs/model-artifacts.md. Refina only reads, with an
anonymous pull token, and never pushes; ``scripts/push_model_artifact.py`` writes.
Nothing is asked unless both ``REFINA_MODELS_HARBOR`` and ``REFINA_MODELS_HARBOR_REPO``
are set. Any failure returns ``None`` with ``staging`` emptied, so the caller falls
back to the Hub. Requests honour HTTP(S)_PROXY and NO_PROXY, so a Pod that reaches
the registry only through an egress proxy works.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import requests

from . import redact

logger = logging.getLogger(__name__)

DEFAULT_SUFFIX = "default"
ARTIFACT_TYPE = "application/vnd.amd.refina.model.v1"
LAYER_TYPE = "application/octet-stream"
MANIFEST_TYPE = "application/vnd.oci.image.manifest.v1+json"
EMPTY_CONFIG = {
    "mediaType": "application/vnd.oci.empty.v1+json",
    "digest": "sha256:44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
    "size": 2,
}
TITLE = "org.opencontainers.image.title"
ANN_REPO = "com.amd.refina.model.repo"
ANN_REVISION = "com.amd.refina.model.revision"
ANN_SOURCE = "com.amd.refina.model.source"
TIMEOUT = (3, 60)
CHUNK = 1 << 20
# A pull gets BUDGET_BASE seconds plus its size at MIN_RATE (bytes/s), several
# times a slow Hub mirror's speed; past that the blob being read is cut off.
BUDGET_BASE = 120.0
MIN_RATE = 1_000_000

_COMMIT = re.compile(r"[0-9a-f]{12,40}")
_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
_TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_unreachable: set[str] = set()
_BAD_ADDRESS = (
    requests.exceptions.MissingSchema,
    requests.exceptions.InvalidSchema,
    requests.exceptions.InvalidURL,
)


class HarborError(Exception):
    """The registry answered, but not with a usable copy of the model."""


class _Unreachable(Exception):
    """The registry did not answer like a registry."""


@dataclass(frozen=True)
class Hit:
    tag: str
    digest: str
    revision: str
    files: int
    bytes: int
    seconds: float


def tag_for(repo_id: str, revision: str | None) -> str | None:
    """``org--name--<commit[:12]>``, ``org--name--default`` or ``None`` (not a commit)."""
    if not revision:
        suffix = DEFAULT_SUFFIX
    elif _COMMIT.fullmatch(revision.lower()):
        suffix = revision.lower()[:12]
    else:
        return None
    tag = f"{repo_id.strip('/').replace('/', '--')}--{suffix}"
    return tag if _TAG.fullmatch(tag) else None


def layer_path(title: Any) -> PurePosixPath:
    """The relative file path a layer title names; anything else is refused."""
    if not isinstance(title, str) or not title or "\\" in title or "\x00" in title:
        raise HarborError(f"bad layer title {title!r}")
    path = PurePosixPath(title)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in title.split("/")):
        raise HarborError(f"layer title {title!r} leaves the model directory")
    return path


def settings() -> tuple[str, str] | None:
    """``(base, repo)`` from the environment; ``None`` when either is unset or the base is ``0``."""
    base = os.environ.get("REFINA_MODELS_HARBOR", "").strip()
    repo = os.environ.get("REFINA_MODELS_HARBOR_REPO", "").strip()
    if not base or base == "0" or not repo:
        return None
    return base.rstrip("/"), repo


def _anonymous(request: requests.PreparedRequest) -> requests.PreparedRequest:
    return request


class _AnonymousSession(requests.Session):
    """Never sends ~/.netrc credentials, which ``trust_env`` would otherwise read."""

    def __init__(self) -> None:
        super().__init__()
        self.auth = _anonymous

    def rebuild_auth(self, prepared_request, response) -> None:
        # The base class would look up ~/.netrc for the host a redirect points to.
        if "Authorization" in prepared_request.headers and self.should_strip_auth(
            response.request.url, prepared_request.url
        ):
            del prepared_request.headers["Authorization"]


def session() -> requests.Session:
    return _AnonymousSession()


def pull_token(s: requests.Session, base: str, repo: str) -> str:
    """Anonymous pull token, asked of ``base`` itself (Harbor's realm may name another host)."""
    reply = s.get(
        f"{base}/service/token",
        params={"service": "harbor-registry", "scope": f"repository:{repo}:pull"},
        timeout=TIMEOUT,
    )
    try:
        token = reply.json()["token"]
    except (ValueError, KeyError, TypeError):
        token = None
    if not isinstance(token, str) or not token:
        raise _Unreachable(f"token reply HTTP {reply.status_code} is not from a registry")
    redact.register(token)
    return token


def check_manifest(manifest: Any, repo_id: str, revision: str | None) -> list[tuple[str, int, str]]:
    """``(digest, size, path)`` per layer, after checking the manifest is this model."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("layers"), list):
        raise HarborError("manifest has no layers")
    notes = manifest.get("annotations") or {}
    if notes.get(ANN_REPO) != repo_id:
        raise HarborError(f"manifest is for {notes.get(ANN_REPO)!r}, not {repo_id}")
    commit = str(notes.get(ANN_REVISION) or "").lower()
    if not _FULL_COMMIT.fullmatch(commit):
        raise HarborError(f"manifest revision {commit!r} is not a full commit")
    if revision and not commit.startswith(revision.lower()):
        raise HarborError(f"manifest revision {commit} does not match {revision}")
    layers, seen = [], set()
    for layer in manifest["layers"]:
        if not isinstance(layer, dict):
            raise HarborError("malformed layer")
        digest, size = layer.get("digest"), layer.get("size")
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            raise HarborError(f"unsupported layer digest {digest!r}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise HarborError(f"bad layer size {size!r}")
        path = str(layer_path((layer.get("annotations") or {}).get(TITLE)))
        if path in seen:
            raise HarborError(f"layer {path} appears twice")
        seen.add(path)
        layers.append((digest, size, path))
    if not layers:
        raise HarborError("manifest has no layers")
    return layers


class _TokenExpired(Exception):
    """The registry (not a redirect target) answered a blob GET with 401: the token ran out."""


class _Deadline:
    """Cuts the blob being read once the whole pull has run past its time budget.

    The per-read timeout alone never fires on a proxy that drips a byte at a time.
    """

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.expired = False
        self._reply: requests.Response | None = None
        self._lock = threading.Lock()
        self._timer = threading.Timer(seconds, self._expire)
        self._timer.daemon = True
        self._timer.start()

    def watch(self, reply: requests.Response | None) -> None:
        with self._lock:
            self._reply = reply
            if self.expired and reply is not None:
                _cut(reply)

    def check(self) -> None:
        if self.expired:
            raise HarborError(f"pull ran past its {self.seconds:.0f} s budget")

    def cancel(self) -> None:
        self._timer.cancel()

    def _expire(self) -> None:
        with self._lock:
            self.expired = True
            if self._reply is not None:
                _cut(self._reply)


def _cut(reply: requests.Response) -> None:
    # urllib3 >= 2.3 shutdown() wakes a read blocked in another thread; close() may not.
    try:
        getattr(reply.raw, "shutdown", reply.close)()
    except Exception:  # noqa: BLE001 - the reader fails either way
        pass


def _download(
    s: requests.Session,
    url: str,
    auth: dict[str, str],
    target: Path,
    digest: str,
    size: int,
    deadline: _Deadline,
) -> None:
    deadline.check()
    target.parent.mkdir(parents=True, exist_ok=True)
    hasher, written = hashlib.sha256(), 0
    try:
        with s.get(url, headers=auth, stream=True, timeout=TIMEOUT) as reply:
            if reply.status_code == 401 and not reply.history:
                raise _TokenExpired(digest)
            if reply.status_code != 200:
                raise HarborError(f"blob {digest} HTTP {reply.status_code}")
            deadline.watch(reply)
            with target.open("wb") as handle:
                for chunk in reply.iter_content(CHUNK):
                    written += len(chunk)
                    if written > size:
                        raise HarborError(
                            f"{target.name}: more than the {size} bytes in the manifest"
                        )
                    hasher.update(chunk)
                    handle.write(chunk)
    except Exception:
        deadline.check()
        raise
    finally:
        deadline.watch(None)
    deadline.check()
    if written != size or f"sha256:{hasher.hexdigest()}" != digest:
        raise HarborError(f"{target.name}: got {written} bytes sha256:{hasher.hexdigest()}")


def _clear(staging: Path) -> None:
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)


def pull(
    repo_id: str, revision: str | None, staging: Path, registry: tuple[str, str] | None = None
) -> Hit | None:
    """Fill the empty ``staging`` from ``registry`` (default: :func:`settings`), or return None."""
    configured = registry or settings()
    if configured is None:
        return None
    base, repo = configured
    revision = None if revision is None else str(revision)
    tag = tag_for(repo_id, revision)
    if tag is None:
        logger.info("harbor skipped: revision %s of %s is not a commit", revision, repo_id)
        return None
    if base in _unreachable:
        return None
    started = time.monotonic()
    s = session()
    stage = "token"
    deadline = None
    try:
        auth = {"Authorization": "Bearer " + pull_token(s, base, repo)}
        stage = "manifest"
        reply = s.get(
            f"{base}/v2/{repo}/manifests/{tag}",
            headers={**auth, "Accept": MANIFEST_TYPE},
            timeout=TIMEOUT,
        )
        if reply.status_code in (401, 403, 404):
            # Harbor answers an anonymous token for a repository that does not exist with 403.
            logger.info("harbor miss %s/%s:%s (HTTP %d)", base, repo, tag, reply.status_code)
            return None
        if reply.status_code != 200:
            raise HarborError(f"manifest HTTP {reply.status_code}")
        stage = "blobs"
        digest = f"sha256:{hashlib.sha256(reply.content).hexdigest()}"
        manifest = json.loads(reply.content)
        layers = check_manifest(manifest, repo_id, revision)
        logger.info("harbor hit %s:%s <- %s, pulling %d files", repo, tag, digest, len(layers))
        deadline = _Deadline(BUDGET_BASE + sum(size for _, size, _ in layers) / MIN_RATE)
        for layer_digest, size, path in layers:
            url = f"{base}/v2/{repo}/blobs/{layer_digest}"
            try:
                _download(s, url, auth, staging / path, layer_digest, size, deadline)
            except _TokenExpired:
                # Retried once per blob with a fresh token; a second 401 is an error.
                auth = {"Authorization": "Bearer " + pull_token(s, base, repo)}
                try:
                    _download(s, url, auth, staging / path, layer_digest, size, deadline)
                except _TokenExpired:
                    raise HarborError(f"blob {layer_digest} HTTP 401 with a fresh token") from None
    except (_Unreachable, requests.ConnectionError, requests.Timeout, *_BAD_ADDRESS) as exc:
        _clear(staging)
        if stage == "blobs":
            logger.warning("harbor error %s (%s), falling back", tag, redact.scrub(str(exc)))
            return None
        _unreachable.add(base)
        logger.warning(
            "harbor unreachable %s (%s), skipped for this process",
            base,
            redact.scrub(str(exc) if isinstance(exc, _Unreachable) else type(exc).__name__),
        )
        return None
    except Exception as exc:  # noqa: BLE001 - any Harbor problem falls back to the Hub
        _clear(staging)
        logger.warning("harbor error %s (%s), falling back", tag, redact.scrub(str(exc)))
        return None
    finally:
        if deadline is not None:
            deadline.cancel()
        s.close()
    hit = Hit(
        tag=tag,
        digest=digest,
        revision=str(manifest["annotations"][ANN_REVISION]).lower(),
        files=len(layers),
        bytes=sum(size for _, size, _ in layers),
        seconds=round(time.monotonic() - started, 1),
    )
    logger.info(
        "harbor pulled %s:%s <- %s: %d files, %.1f MB in %.1f s",
        repo,
        tag,
        digest,
        hit.files,
        hit.bytes / 1e6,
        hit.seconds,
    )
    return hit
