"""scripts/push_model_artifact.py against the fake registry and a stand-in Hub."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from refina import harbor
from tests.fake_registry import COMMIT, TOKEN, digest_of

REPO = Path(__file__).resolve().parents[2]
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TAG = f"Qwen--Qwen2.5-0.5B-Instruct--{COMMIT[:12]}"
DEFAULT_TAG = "Qwen--Qwen2.5-0.5B-Instruct--default"
FILES = {
    ".gitattributes": b"*.safetensors filter=lfs\n",
    "config.json": b'{"model_type": "qwen2"}',
    "model.safetensors": b"\x01" * 4096,
    "onnx/model.onnx": b"onnx",
}
PASSWORD = "s3cret-Harbor-pass"


@pytest.fixture(scope="module")
def script():
    path = REPO / "scripts" / "push_model_artifact.py"
    spec = importlib.util.spec_from_file_location("push_model_artifact", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> dict:
    state = {"downloads": [], "files": dict(FILES), "lfs": {"model.safetensors"}}
    module = ModuleType("huggingface_hub")

    class HfApi:
        def model_info(self, repo_id, revision=None, files_metadata=False):
            assert files_metadata
            siblings = []
            for name, data in FILES.items():
                lfs = None
                if name in state["lfs"]:
                    lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest(), size=len(data))
                siblings.append(SimpleNamespace(rfilename=name, size=len(data), lfs=lfs))
            return SimpleNamespace(sha=COMMIT, siblings=siblings)

    def snapshot_download(**kwargs):
        state["downloads"].append(kwargs)
        root = Path(kwargs["local_dir"])
        for name, data in state["files"].items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(data)
        (root / ".cache" / "huggingface").mkdir(parents=True, exist_ok=True)
        (root / ".cache" / "huggingface" / "x.metadata").write_text("meta")
        return str(root)

    module.HfApi = HfApi  # type: ignore[attr-defined]
    module.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return state


@pytest.fixture
def creds(fake_registry, tmp_path, monkeypatch):
    host = fake_registry.base_url.split("://", 1)[1]
    auth = base64.b64encode(f"robot$push:{PASSWORD}".encode()).decode()
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "config.json").write_text(json.dumps({"auths": {host: {"auth": auth}}}))
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path / "docker"))
    return auth


def run(script, fake_registry, tmp_path, *extra, insecure=True):
    registry = ["--registry", fake_registry.base_url, "--repo", fake_registry.repo]
    flags = ["--insecure"] if insecure else []
    return script.main([MODEL, *registry, *flags, "--workdir", str(tmp_path / "w"), *extra])


def writes(fake_registry) -> list[dict]:
    return [r for r in fake_registry.requests if r["method"] in {"POST", "PUT"}]


def test_dry_run_prints_the_manifest_and_touches_no_registry(
    script, hub, fake_registry, tmp_path, capsys
):
    assert run(script, fake_registry, tmp_path, "--dry-run") == 0
    manifest = json.loads(capsys.readouterr().out)
    assert fake_registry.requests == []
    assert hub["downloads"][0]["revision"] == COMMIT
    layers = {x["annotations"][harbor.TITLE]: x for x in manifest["layers"]}
    assert set(layers) == set(FILES)
    for name, data in FILES.items():
        assert layers[name]["digest"] == digest_of(data)
        assert layers[name]["size"] == len(data)
    assert manifest["annotations"][harbor.ANN_REVISION] == COMMIT
    assert manifest["annotations"][harbor.ANN_REPO] == MODEL
    assert manifest["annotations"][harbor.ANN_SOURCE] == "hf"
    assert manifest["config"] == harbor.EMPTY_CONFIG
    assert not (tmp_path / "w" / TAG).exists()


def test_plain_http_registry_needs_insecure(script, hub, fake_registry, creds, tmp_path, capsys):
    assert run(script, fake_registry, tmp_path, insecure=False) == 1
    assert fake_registry.requests == []
    assert "--insecure" in capsys.readouterr().err
    assert run(script, fake_registry, tmp_path, "--dry-run", insecure=False) == 0


def test_lfs_file_that_differs_from_the_hub_is_not_pushed(
    script, hub, fake_registry, creds, tmp_path
):
    hub["files"]["model.safetensors"] = b"\x02" * 4096
    assert run(script, fake_registry, tmp_path) == 1
    assert writes(fake_registry) == []


def test_push_then_anonymous_pull_matches(script, hub, fake_registry, creds, tmp_path, capsys):
    assert run(script, fake_registry, tmp_path, "--verify") == 0
    out, err = capsys.readouterr()
    digest = digest_of(fake_registry.manifests[TAG])
    assert f"{fake_registry.repo}:{TAG} {digest}" in out
    assert DEFAULT_TAG not in fake_registry.manifests
    for data in FILES.values():
        assert fake_registry.blobs[digest_of(data)] == data
    assert f"verified {TAG} <- {digest}" in err
    token_requests = [r for r in fake_registry.requests if r["path"] == "/service/token"]
    assert token_requests[0]["auth"] == f"Basic {creds}"
    assert "pull%2Cpush" in token_requests[0]["query"]
    for secret in (PASSWORD, creds, TOKEN):
        assert secret not in out + err
    assert not (tmp_path / "w" / TAG).exists()


def test_default_moves_only_when_asked(script, hub, fake_registry, creds, tmp_path):
    assert run(script, fake_registry, tmp_path, "--default", "--verify") == 0
    assert fake_registry.manifests[DEFAULT_TAG] == fake_registry.manifests[TAG]


def test_existing_commit_tag_is_not_overwritten(script, hub, fake_registry, creds, tmp_path):
    fake_registry.manifests[TAG] = b'{"old": true}'
    assert run(script, fake_registry, tmp_path, "--default") == 1
    assert writes(fake_registry) == []
    assert hub["downloads"] == []
    assert fake_registry.manifests[TAG] == b'{"old": true}'


def test_push_only_endpoint_still_refuses_an_existing_tag(
    script, hub, fake_registry, creds, tmp_path
):
    fake_registry.push_only = True
    assert run(script, fake_registry, tmp_path, "--default") == 0
    assert fake_registry.manifests[DEFAULT_TAG] == fake_registry.manifests[TAG]
    pushed = dict(fake_registry.manifests)
    count = len(writes(fake_registry))
    assert run(script, fake_registry, tmp_path, "--default") == 1
    assert len(writes(fake_registry)) == count
    assert fake_registry.manifests == pushed


def test_short_commit_is_written_in_full(script, hub, fake_registry, creds, tmp_path):
    assert run(script, fake_registry, tmp_path, "--commit", COMMIT[:12]) == 0
    manifest = json.loads(fake_registry.manifests[TAG])
    assert manifest["annotations"][harbor.ANN_REVISION] == COMMIT
    assert hub["downloads"][0]["revision"] == COMMIT


def test_commit_the_hub_does_not_resolve_to_is_refused(script, hub, fake_registry, tmp_path):
    assert run(script, fake_registry, tmp_path, "--commit", "f" * 40, "--dry-run") == 1
    assert hub["downloads"] == []


def test_modelscope_cannot_move_the_default_tag(script, hub, fake_registry, creds, tmp_path):
    argv = ["--source", "modelscope", "--commit", COMMIT, "--default"]
    assert run(script, fake_registry, tmp_path, *argv) == 1
    assert fake_registry.requests == []


def test_missing_docker_credentials_fail_before_download(
    script, hub, fake_registry, tmp_path, monkeypatch
):
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path / "nowhere"))
    assert run(script, fake_registry, tmp_path) == 1
    assert hub["downloads"] == []
    assert fake_registry.requests == []


@pytest.mark.parametrize("missing", ["--registry", "--repo"])
def test_registry_and_repository_must_be_given(script, hub, fake_registry, tmp_path, missing):
    argv = {"--registry": fake_registry.base_url, "--repo": fake_registry.repo}
    del argv[missing]
    with pytest.raises(SystemExit) as exited:
        script.main([MODEL, *[x for pair in argv.items() for x in pair], "--dry-run"])
    assert exited.value.code == 2
    assert hub["downloads"] == []
