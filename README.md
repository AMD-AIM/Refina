# Refina

One command to distill a teacher model into a small student.

## Quick start: distill an API teacher

```bash
uv pip install "refina[distill] @ git+https://github.com/AMD-AIM/Refina"
export TEACHER_API_KEY=...          # Token Factory key (required)
refina distill \
  --teacher DeepSeek-V4.1-Flash \
  --student Qwen/Qwen3-1.7B \
  --data hf://<owner>/<name> \
  --epochs 3 --project my-team/qwen-mini --name run1
```

The teacher answers every seed prompt through an OpenAI-compatible API, the
answers are filtered into SFT data, and the student is fine-tuned with TRL
`SFTTrainer` (LoRA by default) on one GPU. Torch comes from the image; the
`distill` extra adds TRL, PEFT and friends.

| Variable | Meaning |
| --- | --- |
| `TEACHER_API_KEY` | teacher API key (required) |
| `TEACHER_BASE_URL` | default `https://developer.amd.com.cn/radeon/api/v1` (Token Factory); any OpenAI-compatible endpoint works |
| `REFINA_REPORT_URL`, `REFINA_REPORT_TOKEN` | report status and upload the run directory ([contract](docs/upload-contract.md)); unset keeps everything local |
| `REFINA_RUN_ID` | run id; falls back to `INSTANCE_ID`, `RUN_ID`, then a generated id |
| `REFINA_RUNS_DIR` | runs root; default `/workspace/runs` when writable, else `./runs` |

`--student Qwen/Qwen3-1.7B` means `hf://Qwen/Qwen3-1.7B`; `ms://` and local paths
work too. Rerun with the same `--name` plus `--resume` after an interruption:
teacher answers already on disk are not requested again and training continues
from the last checkpoint. `refina distill --help` lists the short flags; every
other flag of `refina --engine distill --help` is passed through.

Everything lands in `<runs>/<project>/<name>/`:

| File | Contents |
| --- | --- |
| `config.resolved.yaml` | merged parameters and config, secrets masked |
| `teacher.jsonl` | raw teacher answers with token usage and cost |
| `teacher_failed.jsonl` | prompts the teacher failed on in the last run |
| `sft.jsonl` | filtered prompt/completion training rows |
| `metrics.jsonl` | one row per logged training step (loss, lr, throughput, peak memory) |
| `samples.jsonl` | teacher vs student answers on held-out prompts (`--samples N`) |
| `adapter/` | LoRA weights |
| `merged/` | merged full weights (`--merge`) |
| `checkpoints/` | trainer checkpoints for `--resume` (not in the manifest) |
| `results.json` | status, per-stage counts and timings, tokens, cost, final loss, artifacts |
| `train.log` | refina's log for the run, secrets masked |
| `manifest.json` | relative path, size and sha256 of every file above |

## Engines

`refina distill` is shorthand for `refina --engine distill`. The other engines
cover the rest of knowledge distillation:

- **black box** — a teacher served over an OpenAI-compatible API generates SFT
  data, then the student trains on it (EasyDistill + ms-swift)
- **white box** — teacher and student weights are loaded directly and the student
  learns from the teacher's logits (TRL `DistillationTrainer`), with FSDP2 or
  DeepSpeed ZeRO-3 for multi-GPU runs

TRL and EasyDistill are pinned as versioned extras in `pyproject.toml`
(`trl>=1.17,<1.18`, EasyDistill at its `v2.0.0` Git tag). Heavy engines run in
isolated virtual environments, while the core CLI and test suite remain usable without Torch.

## Container workflow

```bash
git clone https://github.com/AMD-AIM/Refina.git
cd refina
make dev PROFILE=rocm714

./run.sh install                   # start distill2 and install the frameworks
./run.sh teacher-check             # is the teacher API answering?
./run.sh easydistill-swift         # generate SFT data, then train the student
```

Paths, GPUs, model locations and the teacher URL all live in `env.sh`; nothing is
hard-coded in the Python.

## Commands

| Command | What it does |
| --- | --- |
| `./run.sh up` / `down` / `shell` / `status` | `distill2` container lifecycle |
| `./run.sh install` | installs EasyDistill, TRL, ms-swift and refina in the container |
| `./run.sh generate` | seed instructions → teacher API → SFT JSONL |
| `DATASET=<jsonl> ./run.sh sft` | trains the student on an existing SFT JSONL |
| `./run.sh easydistill-swift` | EasyDistill generation + Swift training |
| `./run.sh trl` | white-box distillation from both weight sets |
| `./run.sh trl-fsdp` | FSDP2-sharded white-box distillation across training GPUs |
| `./run.sh trl-zero3` | ZeRO-3 white-box distillation for teachers larger than one GPU |
| `./run.sh test` | unit tests plus the CLI smoke script, on the host |
| `./run.sh smoke` | tiny end-to-end run in the container (needs GPUs) |
| `./run.sh cli ...` | raw `refina` invocation inside the container |

Discover the currently supported capabilities without supplying `--engine`:

```bash
refina --models
refina --datasets
refina --engines
```

These commands print YAML suitable for both humans and scripts. Unknown engine
names, missing model paths, and unsupported dataset inputs include the
corresponding supported names or discovered local paths in their error message.

## Calling the CLI directly

```bash
refina --engine easydistill-swift \
  --teacher-base-url http://127.0.0.1:8000/v1 \
  --teacher-model-id /models/Qwen3.8-27B \
  --input examples/seed_instructions.jsonl \
  --model /models/Qwen3-0.6B \
  --output /output/run-1 \
  --temperature 0.7 --max-tokens 1024 --max-workers 4 \
  --lora-rank 8 --lora-alpha 32 \
  --num-train-epochs 3 --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 --learning-rate 1e-4 \
  --max-length 2048
```

Values resolve in the order **command-line argument > environment variable >
config file**, so `env.sh` can set the constants and a command line only names
what differs. Each engine accepts only the parameters that make sense for it:
passing `--teacher-base-url` to `--engine trl` is a usage error rather than a
silently ignored flag.

External files are optional. Each engine has a built-in production default
config, and any field can be supplied in the command:

```bash
refina --engine trl --show-default-config

refina --engine trl \
  --teacher /models/teacher --student /models/student \
  --dataset /data/prompts.jsonl --output /output/trl \
  --max-steps 500 \
  --learning-rate 2e-5 \
  --lora-rank 16
```

For an API that prefers one argument, pass the complete object with
`--config-json '{"trl":{"max_steps":500},"lora":{"r":16}}'`. `--set` remains
available for rare framework-specific keys. Precedence is: built-in defaults,
then `--config`, then `--config-json`, then `--set`, then explicit flags such as
`--learning-rate`.

Run `refina --help` for the authoritative list. See
[`docs/cli-parameters.md`](docs/cli-parameters.md) for the parameter ownership,
defaults and compatibility tables, [`docs/datasets.md`](docs/datasets.md) for
Hub/Parquet normalization, and `docs/engines.md` for engine behavior.

> **Temporary limitation:** single-machine multi-GPU entrypoints are disabled
> while isolated engine environments are being adapted. The underlying launcher
> code and configs are retained; use `--num-processes 1`.

Single-machine distribution support is retained in the codebase:

Omitting `--num-processes` defaults to one process and exposes only logical GPU
0 to the training framework. Use `--device N` to select another logical GPU.

```bash
# ms-swift uses torchrun internally
refina --engine swift --num-processes 4 \
  --student /models/student --dataset /output/sft.jsonl \
  --output /output/swift-4gpu --learning-rate 1e-4 --lora-rank 8

# TRL relaunches refina ranks under Accelerate
refina --engine trl --num-processes 6 --distributed-strategy zero3 \
  --teacher /models/teacher --student /models/student \
  --dataset examples/prompts.jsonl --output /output/trl-6gpu \
  --max-steps 100 --learning-rate 1e-5 --lora-rank 8
```

Built-in strategies are `fsdp2`, `zero1`, `zero2`, and `zero3`. Use
`--accelerate-config path/to/accelerate.yaml` for a custom launcher config.

## Exit codes

Failures are separated so a shell script can tell a typo from a dead teacher.

| Code | Meaning |
| --- | --- |
| 0 | success |
| 2 | bad or missing arguments, including a missing `TEACHER_API_KEY` for `distill` |
| 3 | config file invalid; teacher key rejected (`TeacherAuthFailed`); teacher model unknown or not a text model (`TeacherModelNotFound`) |
| 4 | dataset content invalid |
| 5 | dataset could not be fetched, or a dataset `sha256` did not match |
| 6 | teacher endpoint unreachable, or rate limited / out of quota for longer than the probe budget (`TeacherRateLimited`) |
| 7 | preflight failed (weights missing, disk full, …) |
| 8 | engine failed |
| 9 | out of memory |
| 10 | training finished but the results could not be uploaded (`UploadFailed`); the run directory is intact |
| 130 | cancelled by Ctrl-C / SIGTERM (code `Cancelled`) |

The process also writes one `REFINA_EVENT <json>` line on stdout per stage
and at exit; see
[`docs/engines.md`](docs/engines.md#progress-events).

## How a run is put together

```text
parse args ─► merge ─► load config ─► resolve data/models ─► preflight ─► engine
                                       container-local cache                    │
                                                                    the expensive part
```

Everything before the engine is cheap, which is the whole point: a wrong path, an
unreachable teacher or a mistyped hyper-parameter name fails in seconds instead of
after minutes of weight loading. Preflight checks hyper-parameter names against
the *installed* framework's argument class, because those names drift between
versions — ms-swift renamed `train_type` to `tuner_type`, and the framework itself
only notices after the model is in memory.

Dataset arguments are *specifications*, not necessarily existing files: a local
path, `https://…`, `hf://org/name` or `ms://org/name` all work, and network
sources are cached under `<work-dir>/cache` keyed by URI and revision. Engines
only ever see local paths.

Model arguments work the same way for training engines: `--student` and TRL's
`--teacher` accept a local path, `hf://org/model`, or `ms://org/model`. Hub
weights are downloaded at runtime into `<work-dir>/models`; use
`--model-cache-dir` and `--model-revision` to override that location or pin a
revision. This allows a Kubernetes Pod to run without shared storage, but its
datasets, weights, and checkpoints disappear when the Pod is deleted unless they
are copied or uploaded first. The `/models`, `/data`, and `/output` path
conventions remain available for deployments that can mount volumes.

```text
src/refina/
  cli.py          entrypoint: parse, dispatch, single exit funnel
  params.py       the parameter table — the parser, validation and per-engine
                  accepted sets are all derived from it
  config.py       YAML/JSON loading, ${ENV} expansion, value precedence
  dataset.py      URI → local path, with a content-addressed cache
  models.py       local/Hub model URI → container-local checkpoint
  fetchers.py     one class per scheme: local, http, hf, modelscope
  preflight.py    cheap checks: writable dirs, disk, weights, teacher, arg names
  context.py      what an engine is allowed to know about the run
  errors.py       exit codes and the single exception type
  launcher.py     multi-GPU: only distributed when explicitly asked
  signals.py      Ctrl-C → stop at a step boundary, then save
  utils.py        atomic writes, JSONL, HTTP session, child processes
  engines/
    base.py       the interface: dataset_specs → preflight → run
    spec.py       EngineSpec: everything the core knows about an engine
    registry.py   reads specs from the refina.engines entry points
    easydistill.py  black box, stage one: teacher API → SFT JSONL
    swift.py        black box, stage two: student SFT
    easydistill_swift.py  both stages chained, with the intermediate JSONL kept
    trl.py          white box, single-GPU or FSDP2-sharded
    noop.py         no frameworks, used to test the CLI itself
```

Adding an engine means adding one module that exports `SPEC`, an entry point
under `refina.engines` and its name in `params.ENGINES` (see
[docs/engines.md](docs/engines.md)); adding a parameter means editing
`params.py` and nothing else.

## Development

```bash
make dev PROFILE=rocm714  # isolated core/engine venvs
make doctor         # verify every engine environment
make check          # lint + unit tests + doctor
make test           # unit tests, no GPU needed
make lint           # ruff
./scripts/smoke-cli.sh   # exit-code contract, no GPU, no network
```

`make dev` uses only standard `venv` and pip operations. It preserves the image's
preinstalled ROCm Torch, installs the core in
`.venv`, and creates `.venvs/swift`, `.venvs/trl`, and
`.venvs/easydistill`. Use `ENGINES=trl` to install only one engine. The selected
profile and engines are recorded in `.distill/environment.lock.json`.

`pip install -e .` remains valid for installing only the lightweight core. It
does not perform network or Git operations.

See [docs/container-image.md](docs/container-image.md) for the container image.
