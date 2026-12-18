# Model artifacts in an OCI registry

Downloading a student from a slow Hub mirror can take more than an hour. For
`hf://` models refina can first ask an in-cluster OCI registry (Harbor, or
anything that speaks the distribution API with anonymous token pulls) for a
copy of the same commit stored as an OCI artifact, and only falls back to
`HF_ENDPOINT` when there is none. The lookup is off unless both variables below
are set. `ms://` models never ask the registry.

## Format

| | |
|---|---|
| repository | whatever `REFINA_MODELS_HARBOR_REPO` names |
| commit tag | `<org>--<name>--<first 12 characters of the commit>`, e.g. `Qwen--Qwen2.5-0.5B-Instruct--7ae557604adf` |
| default tag | `<org>--<name>--default`: the copy a run without `--model-revision` gets |
| manifest | OCI image manifest, `artifactType` `application/vnd.amd.refina.model.v1`, empty config (`application/vnd.oci.empty.v1+json`) |
| layers | one per file, media type `application/octet-stream`, the raw file bytes (not a tar) |
| layer annotation | `org.opencontainers.image.title`: the file's path inside the model directory, e.g. `config.json` or `onnx/model.onnx` |
| manifest annotations | `com.amd.refina.model.repo` (Hub repo id), `com.amd.refina.model.revision` (full 40-character commit), `com.amd.refina.model.source` (`hf` or `modelscope`), `org.opencontainers.image.created` |

The files are the ones `snapshot_download` puts in `local_dir` for that commit,
without the SDK's `.cache/huggingface` bookkeeping. The title annotation is the
one `oras push` writes, so `oras pull` also restores the directory.

Commit tags must be immutable in the registry (in Harbor, a tag immutability
rule on the repository for every tag except `*--default`). Refina pulls by tag
and checks each blob against the manifest, but the manifest's repo id and
commit annotations are written by whoever pushed it, so anyone who can push to
the repository could otherwise point a commit tag at other weights.

## How refina picks it up

| `--model-revision` | tag asked for | counts as a hit when |
|---|---|---|
| empty | `<org>--<name>--default` | the manifest names the same repo id |
| 12 to 40 hex characters | `<org>--<name>--<first 12>` | the repo id matches and the manifest commit starts with the given revision |
| anything else (`main`, `v1.0`) | none, straight to `HF_ENDPOINT` | |

A branch name is not looked up: the default copy may be an older commit than
the branch, and a slower download is better than the wrong weights. For the
same reason a run without `--model-revision` gets whatever commit the default
tag was last moved to, which may lag the Hub; pin `--model-revision` to get a
known commit.

On a hit every layer is streamed into the download's staging directory and its
sha256 and size are checked against the manifest; the directory is then cached
like any other download (`<model cache>/<key>` plus `<key>.done`). The registry
is read with an anonymous pull token from `<registry>/service/token` (never
with credentials, `~/.netrc` included), 3 s to connect and 60 s per read. The
whole pull gets 120 s plus its size at 1 MB/s; past that the blob being read is
cut off and the pull fails. A blob answered with 401 (the token ran out during a
large model) is retried once with a new token.
Requests follow `HTTP_PROXY` / `NO_PROXY` like the rest of the Pod. A Pod that
reaches the registry only through an egress proxy needs the proxy to admit
`GET`/`HEAD` on the registry for two things:
`/service/token?service=harbor-registry&scope=repository:<repo>:pull`
(Refina sends `:` and `/` percent-encoded) and `/v2/<repo>/` manifests and
blobs. If the registry or the proxy is down or refuses, or the token reply is
not a registry's, the registry is skipped for the rest of the process and the
run downloads from `HF_ENDPOINT` as before. A blob redirect to separate
storage that the proxy does not admit fails the same way and the model comes
from `HF_ENDPOINT`.

Anything that goes wrong empties staging and falls back to `HF_ENDPOINT`; the
run never fails because of the registry:

| log line | meaning |
|---|---|
| `harbor hit <repo>:<tag> <- sha256:…` then `harbor pulled … in N s` | the model came from the registry |
| `harbor miss <registry>/<repo>:<tag> (HTTP 404)` | no such tag (401/403 when the repository does not exist or the endpoint is push only) |
| `harbor unreachable <registry> (…), skipped for this process` | no answer, or the token reply is not from a registry; not asked again by this process |
| `harbor error <tag> (…), falling back` | wrong manifest, bad layer title, digest or size mismatch, connection cut while pulling, time budget used up, 401 even with a new token |
| `harbor skipped: revision main of … is not a commit` | branch or tag revision, see above |

The source also goes into the second `downloading` status
([upload-contract.md](upload-contract.md)).

| variable | default | |
|---|---|---|
| `REFINA_MODELS_HARBOR` | unset | registry base URL, e.g. `http://registry.example:5000`; unset or `0` turns the lookup off |
| `REFINA_MODELS_HARBOR_REPO` | unset | repository, e.g. `team/models`; unset turns the lookup off |

The deployment that runs the training Pod sets both; refina has no built-in
registry.

## Pushing a model

Refina only reads. `scripts/push_model_artifact.py` writes, with the
credentials `docker login` stored for the registry host in
`~/.docker/config.json` (it never prints them). It needs `huggingface_hub`, or
`modelscope` for `--source modelscope`, and refina on `PYTHONPATH`. `--registry`
and `--repo` are required. The token request carries the credentials as HTTP
Basic auth, so a plain-http `--registry` is refused unless `--insecure` is given:

```bash
REG="--registry https://registry.example --repo team/models"
# print the manifest for the Hub's current commit, push nothing
PYTHONPATH=src python scripts/push_model_artifact.py Qwen/Qwen2.5-0.5B-Instruct $REG --dry-run
# push a commit, move the default tag to it, then pull it anonymously and compare
PYTHONPATH=src python scripts/push_model_artifact.py Qwen/Qwen2.5-0.5B-Instruct $REG \
    --commit 7ae557604adf --default --verify
```

- Hugging Face goes through `HF_ENDPOINT` (default `https://hf-mirror.com`); a
  short or missing `--commit` is resolved by the Hub and written out in full.
  Every LFS file's sha256 is checked against the Hub before anything is pushed.
- `--source modelscope` needs the full commit in `--commit`. ModelScope commits
  differ from Hugging Face ones and its file list may too, so such a tag is
  found only by a run that asks for that ModelScope commit, and `--default`
  is refused with it.
- The script checks for an existing tag with `tags/list`, so it also works
  against a push-only endpoint that denies manifest and blob GETs. In that
  case give `--pull-registry`, the address the cluster reads from, for
  `--verify` (it defaults to `--registry`).
- An existing commit tag is never overwritten; the script stops before
  downloading, and checks again just before writing the manifest. Two pushes
  of the same commit at once can still race; the immutability rule required
  above closes that. The default tag moves only with `--default`.
- The snapshot is downloaded to a temporary directory (`--workdir` to choose)
  and deleted afterwards unless `--keep`.
