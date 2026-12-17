# Upload contract (`--upload presigned`)

What a `refina distill` container sends to the run service when
`REFINA_REPORT_URL` is set. The service side is not part of this repository;
`tests/fake_upload.py` is a minimal implementation used by the tests.

- `{url}` is `REFINA_REPORT_URL` (no trailing slash), `{run_id}` is the run id
  (`--run-id`, `REFINA_RUN_ID`, `INSTANCE_ID` or `RUN_ID`).
- Every `POST` carries `Authorization: Bearer <REFINA_REPORT_TOKEN>`.
- A `PUT` to a signed URL carries only the headers the service returned for that
  file, never `Authorization`.
- `429` waits for `Retry-After` (seconds or an HTTP date). `5xx` and network
  errors back off `min(1 * 2**(n-1), 30)` seconds. `429`, `5xx` and network
  errors together get at most 5 attempts per request.
- `running` statuses are best effort: each gets 10 seconds, then the run goes on.
- Stage progress statuses and log batches are sent from background threads with
  one attempt each (5 second timeout). A failure, `429` or `5xx` drops that
  update or batch: no retry, no wait for `Retry-After`, and generation, training
  and uploads never wait on them. A cancellation does not wait for them either.
- Logs and error messages show relative paths and status codes only. Signed URLs
  and the token are never logged.
- Status and uploads may be sent more than once; the last one wins.
- Version 1 sends each file in one `PUT`. Multipart uploads will be a separate
  backend once the storage side is settled.

## `POST {url}/runs/{run_id}/status`

```json
{
  "state": "running",
  "stage": "training",
  "progress": {"step": 20, "max_steps": 130},
  "metrics": {"step": 20, "epoch": 1.0, "loss": 1.21, "learning_rate": 9.5e-05,
              "grad_norm": 0.8, "samples_per_second": 14.2, "peak_memory_gb": 9.7,
              "time": 81.4}
}
```

`state` is `running`, `completed`, `failed` or `cancelled`. `stage` is the
current stage (`downloading`, `generating`, `training`, `uploading`).
`progress` and `metrics` come with training updates (every
`upload.metrics_every` steps, default 10). `completed`, `failed` and `cancelled`
carry the full `results.json` as `results`:

```json
{"state": "completed", "stage": "uploading", "results": {"run_id": "inst-7", "status": "completed", "exit_code": 0, "...": "..."}}
```

Response: any `2xx`; the body is ignored.

### Stage progress

`running` statuses outside training carry a `progress` object for their stage:

| stage | `progress` | when |
|---|---|---|
| `downloading` | `{"rows": 200}`, then `{"rows": 200, "model_source": "harbor", "model_tag": "Qwen--Qwen2.5-0.5B-Instruct--7ae557604adf", "model_digest": "sha256:…", "model_seconds": 4.2}` | at most twice, before the first `generating` status: once after the datasets are local, and again after an `hf://` or `ms://` student is local. `rows` counts the distinct prompts that go to the teacher (after `--dataset-max-samples`), so it equals `total` below. `model_source` is `harbor`, `hf`, `modelscope` or `cache` (an earlier run downloaded it); `model_tag` and `model_digest` (the manifest) come only with `harbor`; `model_seconds` is the download time. A local student path, or an engine that sends no first status, sends no second one |
| `generating` | `{"done": 120, "total": 200, "generate_failed": 1}` | as teacher answers come in. `done` counts answered and failed prompts (reused answers included), `generate_failed` the failed ones |
| `uploading` | `{"done": 3, "total": 9, "bytes_done": 40500000, "bytes_total": 40522168}` | after each uploaded file of the final upload (`total` files, `bytes_total` their sizes) |

```json
{"state": "running", "stage": "generating",
 "progress": {"done": 120, "total": 200, "generate_failed": 1}}
```

A progress status goes out only when at least 5 seconds have passed since the
last status of any kind, except a stage's last one (`done == total`), which is
always sent. If the service is slow, a newer update replaces one still waiting.
The `completed` status follows the last `uploading` progress.

## `POST {url}/runs/{run_id}/logs`

Every line the `refina` logger prints (the same lines as `train.log`, with
registered secrets masked and the query string of any URL replaced by `***`):

```json
{"seq": 1765870000, "lines": ["2026-12-16 17:40:01,123 INFO refina.teacher.generate: teacher: 200 new, 0 reused, 0 failed; ..."]}
```

- A batch goes out when its oldest line has waited 2 seconds, or once 200 lines
  or 64 KiB (UTF-8 bytes of the lines) are queued. A batch never holds
  more than 200 lines or 64 KiB; lines are cut at 2000 characters.
- `seq` is `max(previous seq + 1, current Unix time in seconds)`, so it keeps
  increasing when a restarted container starts over. The service drops a batch
  whose `seq` is not above the last one it stored.
- Lines from frameworks that log on their own (for example the Hugging Face
  Trainer) are not included.
- Before `completed` or `failed`, queued lines are sent first (up to 5 seconds).
  Up to 10 000 lines wait while the service is slow; the oldest go first.
- Batches are at least 2 seconds apart, full ones included (at most 30 a
  minute), which stays under the service's own `/logs` limit of 60 requests per
  run per minute. Only the send before `completed` or `failed` skips the gap.
- A batch that fails for any reason, `429` included, is dropped. It is not
  retried and `Retry-After` is not waited for, so logs never hold up statuses,
  uploads or the end of the run.
- Progress statuses come at most every 5 seconds (12 a minute) and count against
  the status limit, not the `/logs` one.

Response: any `2xx`.

## `POST {url}/runs/{run_id}/uploads`

Ask for one signed URL per file:

```json
{"files": [{"path": "adapter/adapter_model.safetensors", "size": 40422168,
            "sha256": "9f2c…"}]}
```

Response:

```json
{"uploads": [{"path": "adapter/adapter_model.safetensors",
              "url": "https://bucket.example/…?X-Amz-Signature=…",
              "headers": {"x-amz-checksum-sha256": "…"}}]}
```

## `PUT <url>`

The raw file body with the returned `headers`. When storage answers `412` or
`403` (signature expired or precondition failed) the client asks
`/uploads` again for that file only and retries, at most 3 re-signs per file.

## `POST {url}/runs/{run_id}/uploads/complete`

```json
{"files": ["adapter/adapter_model.safetensors", "config.resolved.yaml", "manifest.json"]}
```

Response: any `2xx`.

## When each call happens

| moment | calls |
|---|---|
| run starts | `logs` batches begin and continue until the run ends |
| datasets are local | `status` `running`, stage `downloading`, `progress.rows` |
| an `hf://` or `ms://` student is local | `status` `running`, stage `downloading`, `progress.rows` plus `model_source`, `model_seconds` (and `model_tag`, `model_digest` from Harbor) |
| generation starts | `status` `running` (stage `generating`) |
| teacher answers come in | `status` `running`, stage `generating`, `progress` (at most every 5 s, the last one always) |
| every `upload.metrics_every` training steps | `status` `running` with `progress` and `metrics` |
| a checkpoint is saved and `upload.checkpoint_every > 0` divides its step | `uploads` + `PUT` for `checkpoints/checkpoint-N/` |
| success | `uploads` + `PUT` for every file in `manifest.json` and `manifest.json` itself, with a `status` `running` stage `uploading` `progress` after each file (at most every 5 s, the last one always), then the last `logs` batch, then `status` `completed`, then `uploads/complete` |
| failure | `uploads` + `PUT` for `results.json`, `train.log`, `config.resolved.yaml`, `manifest.json`, then the last `logs` batch, then `status` `failed` (best effort) |
| SIGTERM / Ctrl-C | within `upload.cancel_budget` seconds (default 4): `results.json` with `status: cancelled`, `uploads` + `PUT` for `results.json` and `train.log`, then `status` `cancelled`. This also holds while the final upload is running: no further files are started after the signal |

`checkpoints/` is not listed in `manifest.json` and is only uploaded through
`upload.checkpoint_every`.

If the success upload or the `completed` status fails, the run exits with
code 10 (`UploadFailed`) and `results.json` records
`"upload": {"status": "failed", "error": "…"}`. The run directory is complete,
so the upload can be retried from it.
