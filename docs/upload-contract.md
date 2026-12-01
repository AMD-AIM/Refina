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
| run starts | `status` `running` (stage `generating`) |
| every `upload.metrics_every` training steps | `status` `running` with `progress` and `metrics` |
| a checkpoint is saved and `upload.checkpoint_every > 0` divides its step | `uploads` + `PUT` for `checkpoints/checkpoint-N/` |
| success | `uploads` + `PUT` for every file in `manifest.json` and `manifest.json` itself, then `status` `completed`, then `uploads/complete` |
| failure | `uploads` + `PUT` for `results.json`, `train.log`, `config.resolved.yaml`, `manifest.json`, then `status` `failed` (best effort) |
| SIGTERM / Ctrl-C | within `upload.cancel_budget` seconds (default 4): `results.json` with `status: cancelled`, `uploads` + `PUT` for `results.json` and `train.log`, then `status` `cancelled`. This also holds while the final upload is running: no further files are started after the signal |

`checkpoints/` is not listed in `manifest.json` and is only uploaded through
`upload.checkpoint_every`.

If the success upload or the `completed` status fails, the run exits with
code 10 (`UploadFailed`) and `results.json` records
`"upload": {"status": "failed", "error": "…"}`. The run directory is complete,
so the upload can be retried from it.
