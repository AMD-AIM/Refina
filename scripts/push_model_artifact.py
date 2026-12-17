#!/usr/bin/env python3
"""Push one commit of a Hub model to the registry in the format of docs/model-artifacts.md.

Downloads the snapshot (Hugging Face through ``HF_ENDPOINT``, default hf-mirror, or
ModelScope), checks LFS files against the Hub's sha256, uploads one blob per file and
tags the manifest ``org--name--<commit[:12]>``. An existing commit tag is never
overwritten. ``org--name--default`` moves only with ``--default``. Credentials come
from the docker config (``auths[<registry host>]``) and are never printed.

    python scripts/push_model_artifact.py Qwen/Qwen2.5-0.5B-Instruct \
        --registry https://registry.example --repo team/models --default --verify
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from http.cookiejar import DefaultCookiePolicy
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests

from refina import harbor, redact

DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
# Bookkeeping the Hub SDKs write next to the files; not part of the model.
SKIP_DIRS = (".cache", "._____temp")
SKIP_FILES = (".msc", ".mv")
UPLOAD_TIMEOUT = (10, 1800)


class PushError(Exception):
    pass


def log(message: str) -> None:
    print(redact.scrub(message), file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(harbor.CHUNK), b""):
            hasher.update(chunk)
    return f"sha256:{hasher.hexdigest()}"


def _hf_api():
    os.environ.setdefault("HF_ENDPOINT", DEFAULT_HF_ENDPOINT)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import huggingface_hub

    return huggingface_hub


def hub_metadata(source: str, model: str, commit: str | None) -> tuple[str, dict[str, dict]]:
    """Full commit and ``{path: {"size", "sha256"}}`` the Hub publishes for it."""
    if source == "modelscope":
        if not commit or not harbor._FULL_COMMIT.fullmatch(commit.lower()):
            raise PushError("--source modelscope needs --commit with the full 40-character commit")
        return commit.lower(), {}
    hub = _hf_api()
    info = hub.HfApi().model_info(model, revision=commit or None, files_metadata=True)
    sha = str(info.sha or "").lower()
    if not harbor._FULL_COMMIT.fullmatch(sha):
        raise PushError(f"the Hub returned no commit for {model}@{commit or 'default'}")
    if commit and not sha.startswith(commit.lower()):
        raise PushError(f"{model}@{commit} resolves to {sha}")
    files = {}
    for sibling in info.siblings or []:
        lfs = getattr(sibling, "lfs", None)
        if isinstance(lfs, dict):
            digest = lfs.get("sha256")
        else:
            digest = getattr(lfs, "sha256", None)
        files[sibling.rfilename] = {"size": getattr(sibling, "size", None), "sha256": digest}
    return sha, files


def download(source: str, model: str, commit: str, target: Path) -> None:
    if source == "modelscope":
        from modelscope.hub.snapshot_download import snapshot_download

        snapshot_download(model, revision=commit, local_dir=str(target))
    else:
        _hf_api().snapshot_download(
            repo_id=model, repo_type="model", revision=commit, local_dir=str(target)
        )


def model_files(root: Path) -> list[str]:
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if relative.parts[0] in SKIP_DIRS or relative.as_posix() in SKIP_FILES:
            continue
        if path.is_symlink():
            raise PushError(f"{relative} is a symlink")
        if not path.is_file():
            continue
        harbor.layer_path(relative.as_posix())
        files.append(relative.as_posix())
    if not files:
        raise PushError(f"no model files under {root}")
    return files


def build_manifest(
    root: Path, files: list[str], model: str, commit: str, source: str, hub: dict[str, dict]
) -> dict[str, Any]:
    layers = []
    for name in files:
        path = root / name
        digest, size = sha256_file(path), path.stat().st_size
        published = hub.get(name) or {}
        if published.get("sha256") and digest != f"sha256:{published['sha256']}":
            raise PushError(f"{name}: sha256 {digest} differs from the Hub's {published['sha256']}")
        if published.get("size") is not None and size != published["size"]:
            raise PushError(f"{name}: {size} bytes, the Hub says {published['size']}")
        log(f"layer {digest} {size:>14} {name}")
        layers.append(
            {
                "mediaType": harbor.LAYER_TYPE,
                "digest": digest,
                "size": size,
                "annotations": {harbor.TITLE: name},
            }
        )
    missing = sorted(set(hub) - set(files))
    if missing:
        raise PushError(f"the download lacks {', '.join(missing)}")
    return {
        "schemaVersion": 2,
        "mediaType": harbor.MANIFEST_TYPE,
        "artifactType": harbor.ARTIFACT_TYPE,
        "config": dict(harbor.EMPTY_CONFIG),
        "layers": layers,
        "annotations": {
            harbor.ANN_REPO: model,
            harbor.ANN_REVISION: commit,
            harbor.ANN_SOURCE: source,
            "org.opencontainers.image.created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }


def docker_credentials(registry: str) -> tuple[str, str]:
    host = urlparse(registry).netloc
    config = Path(os.environ.get("DOCKER_CONFIG", Path.home() / ".docker")) / "config.json"
    try:
        auth = json.loads(config.read_text(encoding="utf-8"))["auths"][host]["auth"]
        user, _, password = base64.b64decode(auth).decode("utf-8").partition(":")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PushError(f"no docker credentials for {host} in {config}") from exc
    redact.register(auth)
    redact.register(password)
    return user, password


class Registry:
    def __init__(self, base: str, repo: str, credentials: tuple[str, str]) -> None:
        self.base, self.repo, self.credentials = base.rstrip("/"), repo, credentials
        self.session = harbor.session()
        # Pushes go from the operator's machine straight to the registry's push address.
        self.session.trust_env = False
        # Harbor sets a session cookie with the token; writes carrying it fail its CSRF check.
        self.session.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))

    def _auth(self) -> dict[str, str]:
        reply = self.session.get(
            f"{self.base}/service/token",
            params={"service": "harbor-registry", "scope": f"repository:{self.repo}:pull,push"},
            auth=self.credentials,
            timeout=harbor.TIMEOUT,
        )
        if reply.status_code != 200:
            raise PushError(f"token request HTTP {reply.status_code}")
        token = reply.json()["token"]
        redact.register(token)
        return {"Authorization": f"Bearer {token}"}

    def _url(self, kind: str, ref: str) -> str:
        return f"{self.base}/v2/{self.repo}/{kind}/{ref}"

    def has_tag(self, tag: str) -> bool:
        # The push endpoint refuses manifest GETs ("push only") but serves tags/list.
        reply = self.session.get(
            f"{self.base}/v2/{self.repo}/tags/list",
            params={"n": 100000},
            headers=self._auth(),
            timeout=harbor.TIMEOUT,
        )
        if reply.status_code == 404:
            return False
        if reply.status_code != 200:
            raise PushError(f"tags/list HTTP {reply.status_code}")
        return tag in (reply.json().get("tags") or [])

    def upload_blob(self, digest: str, size: int, data: Path | bytes) -> bool:
        """Upload one blob unless the registry has it; True when it was sent."""
        auth = self._auth()
        head = self.session.head(self._url("blobs", digest), headers=auth, timeout=harbor.TIMEOUT)
        if head.status_code == 200:
            return False
        start = self.session.post(
            f"{self.base}/v2/{self.repo}/blobs/uploads/", headers=auth, timeout=harbor.TIMEOUT
        )
        if start.status_code != 202 or not start.headers.get("Location"):
            raise PushError(f"blob upload start HTTP {start.status_code}")
        location = urljoin(self.base + "/", start.headers["Location"])
        location += ("&" if "?" in location else "?") + f"digest={digest}"
        headers = {**auth, "Content-Type": "application/octet-stream", "Content-Length": str(size)}
        if isinstance(data, Path):
            with data.open("rb") as handle:
                reply = self.session.put(
                    location, data=handle, headers=headers, timeout=UPLOAD_TIMEOUT
                )
        else:
            reply = self.session.put(location, data=data, headers=headers, timeout=UPLOAD_TIMEOUT)
        if reply.status_code != 201:
            raise PushError(f"blob {digest} upload HTTP {reply.status_code}")
        return True

    def put_manifest(self, tag: str, body: bytes) -> str:
        reply = self.session.put(
            self._url("manifests", tag),
            data=body,
            headers={**self._auth(), "Content-Type": harbor.MANIFEST_TYPE},
            timeout=harbor.TIMEOUT,
        )
        if reply.status_code not in (200, 201):
            raise PushError(f"manifest {tag} HTTP {reply.status_code}: {reply.text[:200]}")
        digest = f"sha256:{hashlib.sha256(body).hexdigest()}"
        stored = reply.headers.get("Docker-Content-Digest", digest)
        if stored != digest:
            raise PushError(f"manifest {tag} stored as {stored}, pushed {digest}")
        return digest


def verify(registry: str, repo: str, model: str, commit: str | None, expected: dict) -> str:
    """Pull anonymously the way refina does and compare every file; return the digest."""
    with tempfile.TemporaryDirectory(prefix="refina-verify-") as tmp:
        hit = harbor.pull(model, commit, Path(tmp), (registry.rstrip("/"), repo))
        if hit is None:
            raise PushError(f"anonymous pull of {model}@{commit or 'default'} failed")
        got = {
            p.relative_to(tmp).as_posix(): sha256_file(p)
            for p in sorted(Path(tmp).rglob("*"))
            if p.is_file()
        }
    if got != expected:
        raise PushError(f"anonymous pull of {hit.tag} differs from the pushed files")
    log(f"verified {hit.tag} <- {hit.digest}: {hit.files} files")
    return hit.digest


def push(args: argparse.Namespace) -> int:
    if args.source == "modelscope" and args.default:
        # Runs without a revision expect the Hugging Face tree, which ModelScope may not match.
        raise PushError("--default needs --source hf")
    commit, published = hub_metadata(args.source, args.model, args.commit)
    tag = harbor.tag_for(args.model, commit)
    default_tag = harbor.tag_for(args.model, None)
    if tag is None or default_tag is None:
        raise PushError(f"{args.model} does not make a valid tag")
    log(f"{args.source} {args.model}@{commit} -> {args.repo}:{tag}")

    registry = None
    if not args.dry_run:
        if urlparse(args.registry).scheme != "https" and not args.insecure:
            raise PushError(
                f"{args.registry} is not https and the credentials would go in cleartext; "
                "pass --insecure to push anyway"
            )
        registry = Registry(args.registry, args.repo, docker_credentials(args.registry))
        if registry.has_tag(tag):
            raise PushError(f"{args.repo}:{tag} already exists; not overwriting")

    workdir = Path(args.workdir or tempfile.mkdtemp(prefix="refina-push-")) / tag
    try:
        download(args.source, args.model, commit, workdir)
        files = model_files(workdir)
        manifest = build_manifest(workdir, files, args.model, commit, args.source, published)
        body = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        if registry is None:
            print(body.decode("utf-8"))
            return 0
        registry.upload_blob(harbor.EMPTY_CONFIG["digest"], 2, b"{}")
        for layer in manifest["layers"]:
            path = workdir / layer["annotations"][harbor.TITLE]
            sent = registry.upload_blob(layer["digest"], layer["size"], path)
            log(f"{'uploaded' if sent else 'exists  '} {layer['digest']} {path.name}")
        if registry.has_tag(tag):
            raise PushError(f"{args.repo}:{tag} appeared during the push; not overwriting")
        digest = registry.put_manifest(tag, body)
        print(f"{args.repo}:{tag} {digest}")
        if args.default:
            registry.put_manifest(default_tag, body)
            print(f"{args.repo}:{default_tag} {digest}")
        if args.verify:
            expected = {name: sha256_file(workdir / name) for name in files}
            pull_registry = args.pull_registry or args.registry
            for ref in [commit] + ([None] if args.default else []):
                if verify(pull_registry, args.repo, args.model, ref, expected) != digest:
                    raise PushError(f"anonymous pull of {ref or 'default'} is another manifest")
        return 0
    finally:
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="Hub repo id, e.g. Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--source", choices=("hf", "modelscope"), default="hf")
    parser.add_argument("--commit", help="commit to push (default: the Hub's current one)")
    parser.add_argument("--registry", required=True, help="registry base URL to push to")
    parser.add_argument("--repo", required=True, help="registry repository")
    parser.add_argument(
        "--pull-registry",
        help="registry --verify pulls from anonymously (default: --registry)",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="allow a plain-http --registry (the push credentials go in cleartext)",
    )
    parser.add_argument("--default", action="store_true", help="also move org--name--default")
    parser.add_argument("--dry-run", action="store_true", help="download and print the manifest")
    parser.add_argument("--verify", action="store_true", help="pull anonymously and compare")
    parser.add_argument("--workdir", help="where the snapshot is downloaded (default: a temp dir)")
    parser.add_argument("--keep", action="store_true", help="keep the downloaded snapshot")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return push(args)
    except (PushError, harbor.HarborError, requests.RequestException) as exc:
        log(f"error: {exc}")
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
