"""``hf://`` models come from the registry first and fall back to the Hub on any failure."""

from __future__ import annotations

import json
import logging
import socket
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

from refina import harbor
from refina.models import ModelSpec, resolve_model
from tests.fake_registry import COMMIT, REPO, TOKEN, model_manifest

REPO_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TAG = f"Qwen--Qwen2.5-0.5B-Instruct--{COMMIT[:12]}"
REGISTRY = "http://registry.example:5000"
FILES = {
    "config.json": b'{"model_type": "qwen2"}',
    "model.safetensors": bytes(range(256)) * 64,
    "onnx/model.onnx": b"onnx-bytes",
}


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """A stand-in ``huggingface_hub`` that writes one marker file."""
    calls: list[dict] = []
    module = ModuleType("huggingface_hub")

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        target = Path(kwargs["local_dir"])
        (target / "from-hub.json").write_text("{}", encoding="utf-8")
        return str(target)

    module.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return calls


def publish(registry, tag: str = TAG, files: dict[str, bytes] = FILES, **kwargs) -> str:
    manifest, blobs = model_manifest(files, kwargs.pop("repo_id", REPO_ID), **kwargs)
    return registry.add(tag, manifest, blobs)


def tree(root: Path) -> dict[str, bytes]:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in files}


def leftovers(cache: Path) -> list[str]:
    return [p.name for p in cache.iterdir() if ".tmp-" in p.name]


def test_tag_rule():
    assert harbor.tag_for(REPO_ID, COMMIT) == TAG
    assert harbor.tag_for(REPO_ID, COMMIT[:12].upper()) == TAG
    assert harbor.tag_for(REPO_ID, None) == "Qwen--Qwen2.5-0.5B-Instruct--default"
    assert harbor.tag_for(REPO_ID, "") == "Qwen--Qwen2.5-0.5B-Instruct--default"
    assert harbor.tag_for(REPO_ID, "main") is None
    assert harbor.tag_for(REPO_ID, "v1.0") is None
    assert harbor.tag_for(REPO_ID, COMMIT[:11]) is None


@pytest.mark.parametrize("title", ["../x", "/etc/passwd", "a/../../x", "a//b", "./a", "", "a\\b"])
def test_layer_titles_outside_the_model_are_refused(title):
    with pytest.raises(harbor.HarborError):
        harbor.layer_path(title)


def test_nested_layer_title_is_a_relative_path():
    assert harbor.layer_path("onnx/model.onnx").as_posix() == "onnx/model.onnx"


def test_hit_pulls_every_layer_and_skips_the_hub(fake_registry, hub, tmp_path, caplog):
    digest = publish(fake_registry)
    cache = tmp_path / "models"
    report: dict = {}
    with caplog.at_level(logging.INFO, logger="refina"):
        result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), cache, report)

    assert tree(result) == FILES
    assert hub == []
    assert leftovers(cache) == []
    assert report["model_source"] == "harbor"
    assert report["model_tag"] == TAG
    assert report["model_digest"] == digest
    assert isinstance(report["model_seconds"], float)
    marker = json.loads(next(cache.glob("*.done")).read_text())
    assert marker["path"] == str(result)
    assert marker["model_source"] == "harbor"
    assert f"harbor hit {REPO}:{TAG} <- {digest}" in caplog.text
    assert TOKEN not in caplog.text
    assert f"/v2/{REPO}/manifests/{TAG}" in fake_registry.paths()

    served = len(fake_registry.requests)
    again: dict = {}
    assert resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), cache, again) == result
    assert again["model_source"] == "cache"
    assert len(fake_registry.requests) == served


def pod_proxy(monkeypatch: pytest.MonkeyPatch, proxy: str) -> None:
    """A Pod whose only way to the registry is its HTTP proxy."""
    monkeypatch.setenv("REFINA_MODELS_HARBOR", REGISTRY)
    monkeypatch.setenv("REFINA_MODELS_HARBOR_REPO", REPO)
    monkeypatch.setenv("HTTP_PROXY", proxy)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,.svc,.svc.cluster.local")


def test_hit_goes_through_the_pod_proxy(fake_registry, hub, tmp_path, monkeypatch):
    # The fake also answers absolute-form requests, so it stands in for the egress proxy.
    publish(fake_registry)
    pod_proxy(monkeypatch, fake_registry.base_url)
    result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "m")
    assert tree(result) == FILES
    assert hub == []
    assert {r["proxied_to"] for r in fake_registry.requests} == {"registry.example:5000"}
    # The proxy's ACL admits exactly this token query and the repository's /v2/ paths.
    assert fake_registry.requests[0]["query"] == (
        "service=harbor-registry&scope=repository%3Aexample%2Fmodels%3Apull"
    )
    assert all(r["path"].startswith(f"/v2/{REPO}/") for r in fake_registry.requests[1:])


def test_proxy_that_refuses_the_registry_falls_back_once(fake_registry, hub, tmp_path, monkeypatch):
    fake_registry.token_reply = (403, b"<html>ERR_ACCESS_DENIED</html>")
    pod_proxy(monkeypatch, fake_registry.base_url)
    resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "a")
    resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "b")
    assert fake_registry.paths() == ["/service/token"]
    assert harbor._unreachable == {REGISTRY}
    assert len(hub) == 2


def test_proxy_that_is_down_falls_back_once(hub, tmp_path, monkeypatch, caplog):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    pod_proxy(monkeypatch, f"http://127.0.0.1:{port}")
    with caplog.at_level(logging.INFO, logger="refina"):
        resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "a")
        resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "b")
    assert harbor._unreachable == {REGISTRY}
    assert caplog.text.count(f"harbor unreachable {REGISTRY}") == 1
    assert len(hub) == 2


def test_pull_sends_no_netrc_credentials(fake_registry, hub, tmp_path, monkeypatch):
    netrc = tmp_path / "netrc"
    netrc.write_text("machine 127.0.0.1 login robot password robot-secret\n", encoding="utf-8")
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))
    publish(fake_registry)
    result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "m")
    assert tree(result) == FILES
    assert fake_registry.requests[0]["path"] == "/service/token"
    assert fake_registry.requests[0]["auth"] == ""
    assert all(r["auth"] in {"", f"Bearer {TOKEN}"} for r in fake_registry.requests)


def test_blob_redirect_sends_no_netrc_credentials(fake_registry, hub, tmp_path, monkeypatch):
    from tests.fake_registry import FakeRegistry, digest_of

    storage = FakeRegistry()
    storage_port = storage.start().rsplit(":", 1)[1]
    try:
        netrc = tmp_path / "netrc"
        netrc.write_text("machine localhost login robot password robot-secret\n", encoding="utf-8")
        netrc.chmod(0o600)
        monkeypatch.setenv("NETRC", str(netrc))
        publish(fake_registry)
        weights = digest_of(FILES["model.safetensors"])
        fake_registry.redirect[weights] = (
            f"http://localhost:{storage_port}/v2/{REPO}/blobs/{weights}"
        )
        resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "m")
        assert [r["auth"] for r in storage.requests] == [""]
    finally:
        storage.stop()


def test_short_commit_needs_the_manifest_commit_to_match(fake_registry, hub, tmp_path):
    publish(fake_registry, commit="0123456789ab" + "f" * 28)
    result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT[:12]), tmp_path / "m")
    assert tree(result) == FILES
    fake_registry.manifests.clear()

    publish(fake_registry, commit="0123456789ab" + "f" * 28)
    result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "n")
    assert tree(result) == {"from-hub.json": b"{}"}
    assert len(hub) == 1


def test_manifest_for_another_repo_is_not_a_hit(fake_registry, hub, tmp_path):
    publish(fake_registry, repo_id="Qwen/other")
    result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "m")
    assert tree(result) == {"from-hub.json": b"{}"}


def test_miss_falls_back_to_the_hub(fake_registry, hub, tmp_path, caplog):
    report: dict = {}
    spec = ModelSpec(f"hf://{REPO_ID}", revision=COMMIT)
    with caplog.at_level(logging.INFO, logger="refina"):
        result = resolve_model(spec, tmp_path / "m", report)
    assert tree(result) == {"from-hub.json": b"{}"}
    assert hub[0]["revision"] == COMMIT
    assert report["model_source"] == "hf"
    assert f"harbor miss {fake_registry.base_url}/{REPO}:{TAG}" in caplog.text


def test_empty_revision_uses_the_default_tag(fake_registry, hub, tmp_path):
    publish(fake_registry, tag="Qwen--Qwen2.5-0.5B-Instruct--default")
    result = resolve_model(ModelSpec(f"hf://{REPO_ID}"), tmp_path / "m")
    assert tree(result) == FILES
    assert hub == []


def test_branch_revision_does_not_ask_the_registry(fake_registry, hub, tmp_path):
    publish(fake_registry, tag="Qwen--Qwen2.5-0.5B-Instruct--default")
    resolve_model(ModelSpec(f"hf://{REPO_ID}", revision="main"), tmp_path / "m")
    assert fake_registry.requests == []
    assert hub[0]["revision"] == "main"


def test_revision_that_is_not_a_string_is_looked_up_as_text(fake_registry, tmp_path):
    # An all-digit short commit read from YAML arrives as an int.
    assert harbor.pull(REPO_ID, 123456789012, tmp_path / "staging") is None  # type: ignore[arg-type]
    assert fake_registry.paths()[-1] == (
        f"/v2/{REPO}/manifests/Qwen--Qwen2.5-0.5B-Instruct--123456789012"
    )


@pytest.mark.parametrize("unset", ["REFINA_MODELS_HARBOR", "REFINA_MODELS_HARBOR_REPO"])
def test_unset_variable_sends_no_request(fake_registry, hub, tmp_path, monkeypatch, unset):
    publish(fake_registry)
    monkeypatch.delenv(unset)
    resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "m")
    assert fake_registry.requests == []
    assert len(hub) == 1


def test_disabled_sends_no_request(fake_registry, hub, tmp_path, monkeypatch):
    publish(fake_registry)
    monkeypatch.setenv("REFINA_MODELS_HARBOR", "0")
    resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "m")
    assert fake_registry.requests == []
    assert len(hub) == 1


def test_modelscope_never_asks_the_registry(fake_registry, tmp_path, monkeypatch):
    modelscope = ModuleType("modelscope")
    hub_mod = ModuleType("modelscope.hub")
    download = ModuleType("modelscope.hub.snapshot_download")

    def snapshot_download(repo_id, **kwargs):
        target = Path(kwargs["cache_dir"]) / "m"
        target.mkdir(parents=True)
        (target / "config.json").write_text("{}", encoding="utf-8")
        return str(target)

    download.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modelscope", modelscope)
    monkeypatch.setitem(sys.modules, "modelscope.hub", hub_mod)
    monkeypatch.setitem(sys.modules, "modelscope.hub.snapshot_download", download)
    report: dict = {}
    resolve_model(ModelSpec(f"ms://{REPO_ID}", revision=COMMIT), tmp_path / "m", report)
    assert fake_registry.requests == []
    assert report["model_source"] == "modelscope"


def test_digest_mismatch_cleans_staging_and_falls_back(fake_registry, hub, tmp_path, caplog):
    manifest_digest = publish(fake_registry)
    fake_registry.corrupt.add(model_manifest(FILES, REPO_ID)[0]["layers"][2]["digest"])
    cache = tmp_path / "m"
    with caplog.at_level(logging.INFO, logger="refina"):
        result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), cache)
    assert tree(result) == {"from-hub.json": b"{}"}
    assert leftovers(cache) == []
    assert f"harbor error {TAG}" in caplog.text
    assert manifest_digest in caplog.text
    assert harbor._unreachable == set()


def test_cut_connection_on_the_last_layer_falls_back(fake_registry, hub, tmp_path):
    publish(fake_registry)
    fake_registry.cut.add(model_manifest(FILES, REPO_ID)[0]["layers"][2]["digest"])
    cache = tmp_path / "m"
    result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), cache)
    assert tree(result) == {"from-hub.json": b"{}"}
    assert leftovers(cache) == []
    done = json.loads(next(cache.glob("*.done")).read_text())
    assert done["model_source"] == "hf"


@pytest.mark.parametrize("title", ["../escaped.json", "/tmp/escaped.json"])
def test_layer_title_outside_the_model_falls_back(fake_registry, hub, tmp_path, title):
    publish(fake_registry, files={"config.json": b"{}", title: b"evil"})
    cache = tmp_path / "m"
    result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), cache)
    assert tree(result) == {"from-hub.json": b"{}"}
    assert not (cache / "escaped.json").exists()
    assert not (tmp_path / "escaped.json").exists()
    blob_gets = [p for p in fake_registry.paths() if "/blobs/" in p]
    assert blob_gets == []


def test_unreachable_is_tried_once_per_process(hub, tmp_path, monkeypatch, caplog):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("REFINA_MODELS_HARBOR", base)
    monkeypatch.setenv("REFINA_MODELS_HARBOR_REPO", REPO)
    calls = []
    real_session = harbor.session

    def counting_session():
        calls.append(1)
        return real_session()

    monkeypatch.setattr(harbor, "session", counting_session)
    with caplog.at_level(logging.INFO, logger="refina"):
        resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "a")
        resolve_model(ModelSpec("hf://Qwen/Qwen2.5-1.5B-Instruct", revision=COMMIT), tmp_path / "b")
    assert calls == [1]
    assert len(hub) == 2
    assert f"harbor unreachable {base}" in caplog.text


def test_address_without_a_scheme_is_tried_once(hub, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("REFINA_MODELS_HARBOR", "registry.example:5000")
    monkeypatch.setenv("REFINA_MODELS_HARBOR_REPO", REPO)
    with caplog.at_level(logging.INFO, logger="refina"):
        resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "a")
        resolve_model(ModelSpec("hf://Qwen/Qwen2.5-1.5B-Instruct", revision=COMMIT), tmp_path / "b")
    assert harbor._unreachable == {"registry.example:5000"}
    assert caplog.text.count("harbor unreachable registry.example:5000") == 1
    assert len(hub) == 2


def test_blob_longer_than_its_manifest_size_stops_early(tmp_path):
    class Reply:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_content(self, size):
            return iter([b"x"] * 1000)

    class Session:
        def get(self, *args, **kwargs):
            return Reply()

    target = tmp_path / "f"
    deadline = harbor._Deadline(60)
    with pytest.raises(harbor.HarborError):
        harbor._download(Session(), "u", {}, target, "sha256:" + "0" * 64, 2, deadline)
    deadline.cancel()
    assert target.stat().st_size <= 3


def test_token_that_expires_mid_pull_is_renewed_once(fake_registry, hub, tmp_path):
    publish(fake_registry)
    fake_registry.revoke_after = 1
    result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "m")
    assert tree(result) == FILES
    assert hub == []
    assert fake_registry.paths().count("/service/token") == 2


def test_fresh_token_still_refused_falls_back(fake_registry, hub, tmp_path, caplog):
    publish(fake_registry)
    fake_registry.revoke_after = 1
    fake_registry.revoke_repeat = True
    cache = tmp_path / "m"
    with caplog.at_level(logging.INFO, logger="refina"):
        result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), cache)
    assert tree(result) == {"from-hub.json": b"{}"}
    assert leftovers(cache) == []
    assert fake_registry.paths().count("/service/token") == 2
    assert "HTTP 401 with a fresh token" in caplog.text
    assert harbor._unreachable == set()


def test_stalled_blob_is_cut_at_the_pull_budget(fake_registry, hub, tmp_path, monkeypatch, caplog):
    publish(fake_registry)
    fake_registry.drip.add(model_manifest(FILES, REPO_ID)[0]["layers"][1]["digest"])
    monkeypatch.setattr(harbor, "BUDGET_BASE", 0.5)
    cache = tmp_path / "m"
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="refina"):
        result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), cache)
    assert time.monotonic() - started < 10
    assert tree(result) == {"from-hub.json": b"{}"}
    assert leftovers(cache) == []
    assert "pull ran past its 1 s budget" in caplog.text


def test_token_reply_that_is_not_a_registry_counts_as_unreachable(fake_registry, hub, tmp_path):
    publish(fake_registry)
    fake_registry.token_reply = (200, b"<html>proxy says no</html>")
    resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "a")
    resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "b")
    assert fake_registry.paths() == ["/service/token"]
    assert harbor._unreachable == {fake_registry.base_url}
    assert len(hub) == 2


def test_custom_repository(fake_registry, hub, tmp_path, monkeypatch):
    fake_registry.repo = "team/models"
    publish(fake_registry)
    monkeypatch.setenv("REFINA_MODELS_HARBOR_REPO", "team/models")
    result = resolve_model(ModelSpec(f"hf://{REPO_ID}", revision=COMMIT), tmp_path / "m")
    assert tree(result) == FILES
    token = fake_registry.requests[0]
    assert "repository%3Ateam%2Fmodels%3Apull" in token["query"]
    assert all(r["auth"] in {"", f"Bearer {TOKEN}"} for r in fake_registry.requests)
