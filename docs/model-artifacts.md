# Model artifacts in Harbor

Downloading a student from the Hub mirror inside the Wuxi cluster can take more
than an hour (Qwen2.5-0.5B-Instruct came in at about 0.17 MB/s). For `hf://`
models refina first asks a registry in the cluster, the Wuxi Harbor, for a copy
of the same commit stored as an OCI artifact, and only falls back to
`HF_ENDPOINT` when there is none. `ms://` models never ask the registry.

## Format

| | |
|---|---|
| repository | `radeon-cloud-global/refina-models` (`REFINA_MODELS_HARBOR_REPO`) |
| commit tag | `<org>--<name>--<first 12 characters of the commit>`, e.g. `Qwen--Qwen2.5-0.5B-Instruct--7ae557604adf` |
| default tag | `<org>--<name>--default`: the copy a run without `--model-revision` gets |
| manifest | OCI image manifest, `artifactType` `application/vnd.amd.refina.model.v1`, empty config (`application/vnd.oci.empty.v1+json`) |
| layers | one per file, media type `application/octet-stream`, the raw file bytes (not a tar) |
| layer annotation | `org.opencontainers.image.title`: the file's path inside the model directory, e.g. `config.json` or `onnx/model.onnx` |
| manifest annotations | `com.amd.refina.model.repo` (Hub repo id), `com.amd.refina.model.revision` (full 40-character commit), `com.amd.refina.model.source` (`hf` or `modelscope`), `org.opencontainers.image.created` |

The files are the ones `snapshot_download` puts in `local_dir` for that commit,
without the SDK's `.cache/huggingface` bookkeeping. The title annotation is the
one `oras push` writes, so `oras pull` also restores the directory.

## How refina picks it up

| `--model-revision` | tag asked for | counts as a hit when |
|---|---|---|
| empty | `<org>--<name>--default` | the manifest names the same repo id |
| 12 to 40 hex characters | `<org>--<name>--<first 12>` | the repo id matches and the manifest commit starts with the given revision |
| anything else (`main`, `v1.0`) | none, straight to `HF_ENDPOINT` | |

A branch name is not looked up: the default copy may be an older commit than
the branch, and a slower download is better than the wrong weights.

On a hit every layer is streamed into the download's staging directory and its
sha256 and size are checked against the manifest; the directory is then cached
like any other download (`<model cache>/<key>` plus `<key>.done`). The registry
is read with an anonymous pull token from `<registry>/service/token` (never
with credentials, `~/.netrc` included), 3 s to connect and 60 s per read.
Requests follow `HTTP_PROXY` / `NO_PROXY` like the rest of the Pod. On Radeon
Cloud the training Pod has no direct route to Harbor, so its egress proxy has
to admit `GET`/`HEAD` on `http://10.5.10.12:1808` for exactly two things:
`/service/token?service=harbor-registry&scope=repository:radeon-cloud-global/refina-models:pull`
(Refina sends `:` and `/` percent-encoded) and `/v2/radeon-cloud-global/refina-models/`
manifests and blobs. If the proxy is down or refuses, or the token reply is
not a registry's, the registry is skipped for the rest of the process and the
run downloads from `HF_ENDPOINT` as before. The proxy admits only the
registry's own address: if Harbor ever answers a blob with a redirect to
separate storage, that request is refused and the model comes from
`HF_ENDPOINT`.

`10.5.10.12` is only reachable from the Wuxi cluster. This works while the
training Pods run there (today the CN site's runs land on the Wuxi Global
stack); a training Pod scheduled anywhere else, an AKS node for example,
cannot reach it and always falls back to `HF_ENDPOINT`.

Anything that goes wrong empties staging and falls back to `HF_ENDPOINT`; the
run never fails because of the registry:

| log line | meaning |
|---|---|
| `harbor hit <repo>:<tag> <- sha256:…` then `harbor pulled … in N s` | the model came from the registry |
| `harbor miss <registry>/<repo>:<tag> (HTTP 404)` | no such tag (401/403 when the repository does not exist or the endpoint is push only) |
| `harbor unreachable <registry> (…), skipped for this process` | no answer, or the token reply is not from a registry; not asked again by this process |
| `harbor error <tag> (…), falling back` | wrong manifest, bad layer title, digest or size mismatch, connection cut while pulling |
| `harbor skipped: revision main of … is not a commit` | branch or tag revision, see above |

The source also goes into the second `downloading` status
([upload-contract.md](upload-contract.md)).

| variable | default | |
|---|---|---|
| `REFINA_MODELS_HARBOR` | `http://10.5.10.12:1808` | registry base URL; `0` turns the lookup off |
| `REFINA_MODELS_HARBOR_REPO` | `radeon-cloud-global/refina-models` | repository |

## Pushing a model

Refina only reads. `scripts/push_model_artifact.py` writes, with the
credentials `docker login` stored for the registry host in
`~/.docker/config.json` (it never prints them). It needs `huggingface_hub`, or
`modelscope` for `--source modelscope`, and refina on `PYTHONPATH`:

```bash
# print the manifest for the Hub's current commit, push nothing
PYTHONPATH=src python scripts/push_model_artifact.py Qwen/Qwen2.5-0.5B-Instruct --dry-run
# push a commit, move the default tag to it, then pull it anonymously and compare
PYTHONPATH=src python scripts/push_model_artifact.py Qwen/Qwen2.5-0.5B-Instruct \
    --commit 7ae557604adf --default --verify
```

- Hugging Face goes through `HF_ENDPOINT` (default `https://hf-mirror.com`); a
  short or missing `--commit` is resolved by the Hub and written out in full.
  Every LFS file's sha256 is checked against the Hub before anything is pushed.
- `--source modelscope` needs the full commit in `--commit`. ModelScope commits
  differ from Hugging Face ones and its file list may too, so such a tag is
  found only by a run that asks for that ModelScope commit, and `--default`
  is refused with it.
- The registry defaults to `http://36.150.116.202:1808`, the push entry of the
  same Harbor that the cluster reads at `10.5.10.12:1808`. That entry is push
  only (manifest and blob GETs are denied), so the script checks for an
  existing tag with `tags/list`, and `--verify` pulls from `--pull-registry`
  (default `http://10.5.10.12:1808`), which only answers inside the Wuxi
  network.
- An existing commit tag is never overwritten; the script stops before
  downloading, and checks again just before writing the manifest. Two pushes
  of the same commit at once can still race; a Harbor tag immutability rule
  on commit tags (not on `*--default`) closes that. The default tag moves
  only with `--default`.
- The snapshot is downloaded to a temporary directory (`--workdir` to choose)
  and deleted afterwards unless `--keep`.
