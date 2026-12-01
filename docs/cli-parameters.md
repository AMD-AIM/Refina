# CLI 参数分层与兼容矩阵

`refina` 目前提供 73 个一级参数（另有 `--models`、`--datasets`、`--engines`
三个目录查询参数）。参数不是所有引擎通用：解析后会根据
`--engine` 校验，不属于当前引擎的参数会直接报错，不会被静默忽略。

参数分为六层：

1. 全局运行参数：所有引擎通用。
2. 教师生成参数：`easydistill` 与 `easydistill-swift` 使用。
3. 通用训练参数：`swift`、`trl` 与 `easydistill-swift` 使用。
4. Swift 专属参数。
5. TRL 白盒蒸馏专属参数。
6. 模型、数据与分布式运行参数。
7. API 蒸馏（`distill`）参数，见文末单独一节。

当前命令形式是 `refina --engine trl ...`。如果未来改为
`refina trl ...` 子命令，参数归属保持不变，只改变帮助信息和解析形式：
`refina trl --help` 只显示全局、通用训练及 TRL 专属参数。

图例：✓ 表示引擎接受该参数，— 表示不接受。`E` = EasyDistill，
`S` = Swift，`T` = TRL，`ES` = EasyDistill-Swift。

## 全局运行参数（18）

| 参数 | 类型 | 默认值 | E | S | T | ES | 说明 |
| --- | --- | --- | :-: | :-: | :-: | :-: | --- |
| `--engine` | string | 必填 | ✓ | ✓ | ✓ | ✓ | 选择 `easydistill`、`swift`、`trl` 或 `easydistill-swift` |
| `--output` | path | 必填 | ✓ | ✓ | ✓ | ✓ | 生成引擎使用 JSONL 文件，其余引擎使用目录 |
| `--config` | path | 无 | ✓ | ✓ | ✓ | ✓ | 可选外部 YAML/JSON 配置 |
| `--config-json` | JSON/YAML | 无 | ✓ | ✓ | ✓ | ✓ | 命令内传入完整或部分配置 |
| `--show-default-config` | bool | false | ✓ | ✓ | ✓ | ✓ | 打印当前引擎内置配置后退出 |
| `--set` | `key=value` | 无 | ✓ | ✓ | ✓ | ✓ | 覆盖未提升为一级参数的框架字段，可重复 |
| `--run-id` | string | 时间戳 ID | ✓ | ✓ | ✓ | ✓ | 本次运行标识 |
| `--work-dir` | path | `~/.cache/refina` | ✓ | ✓ | ✓ | ✓ | 缓存及中间文件目录 |
| `--model-cache-dir` | path | `<work-dir>/models` | — | ✓ | ✓ | ✓ | Hub 模型的容器本地缓存 |
| `--model-revision` | string | Hub 默认版本 | — | ✓ | ✓ | ✓ | Teacher/Student 模型 revision 或 commit |
| `--dataset-cache-dir` | path | `<work-dir>/cache` | ✓ | ✓ | ✓ | ✓ | 网络数据集缓存目录 |
| `--dataset-format` | string | `auto` | ✓ | ✓ | ✓ | ✓ | `auto`、`jsonl`、`json`、`parquet` 或 `arrow` |
| `--dataset-revision` | string | Hub 默认版本 | ✓ | ✓ | ✓ | ✓ | 数据集 revision 或 commit |
| `--dataset-subset` | string | 无 | ✓ | ✓ | ✓ | ✓ | Hugging Face / ModelScope 数据集子集 |
| `--dataset-split` | string | `train` | ✓ | ✓ | ✓ | ✓ | 选择 train、validation、test 等 split |
| `--dataset-max-samples` | int | 无限制 | ✓ | ✓ | ✓ | ✓ | 确定性抽样的最大标准化样本数 |
| `--dataset-shuffle-seed` | int | `42` | ✓ | ✓ | ✓ | ✓ | 抽样随机种子 |
| `--dataset-sha256` | string | 无 | ✓ | ✓ | ✓ | ✓ | 数据文件的 `sha256:<hex>`；不匹配时退出码 5（环境变量 `DATASET_SHA256`） |

## 教师生成参数（14）

| 参数 | 类型 | 默认值 | E | S | T | ES | 说明 |
| --- | --- | --- | :-: | :-: | :-: | :-: | --- |
| `--job-type` | string | `instruct_distill` | ✓ | — | — | ✓ | EasyDistill 任务类型 |
| `--backend-type` | string | `openai` | ✓ | — | — | ✓ | 教师 API 后端类型 |
| `--system-prompt` | string | `You are a helpful assistant.` | ✓ | — | — | ✓ | 教师系统提示词 |
| `--temperature` | float | E/ES `0.7`；T `1.0` | ✓ | — | ✓ | ✓ | E/ES 为生成温度，T 为蒸馏温度 |
| `--max-tokens` | int | E `512`；ES `1024` | ✓ | — | — | ✓ | 教师单次生成的最大 token 数 |
| `--max-workers` | int | `4` | ✓ | — | — | ✓ | 并发教师请求数 |
| `--show-progress` / `--no-show-progress` | bool | true | ✓ | — | — | ✓ | 是否显示生成进度 |
| `--instruction-key` | string | `instruction` | ✓ | — | — | ✓ | 种子 JSON 中的指令字段 |
| `--skip-empty` / `--no-skip-empty` | bool | true | ✓ | — | — | ✓ | 是否跳过空指令 |
| `--min-length` | int | `10` | ✓ | — | — | ✓ | 最短指令长度 |
| `--teacher-base-url` | URL | 必填或配置提供 | ✓ | — | — | ✓ | OpenAI 兼容教师地址 |
| `--teacher-model-id` | string | 必填或配置提供 | ✓ | — | — | ✓ | API 暴露的教师模型 ID |
| `--teacher-api-key` | string | `EMPTY` | ✓ | — | — | ✓ | 教师 API 密钥 |
| `--input` | URI/path | 必填或配置提供 | ✓ | — | — | ✓ | 种子指令数据 |

`--temperature` 是跨领域参数，但含义由引擎限定。若后续采用子命令，
可以继续保留相同名称，因为每个子命令拥有独立帮助信息。

## 通用训练参数（12）

| 参数 | 类型 | 默认值 | E | S | T | ES | 说明 |
| --- | --- | --- | :-: | :-: | :-: | :-: | --- |
| `--lora-rank` | int | `8` | — | ✓ | ✓ | ✓ | LoRA rank |
| `--lora-alpha` | int | `32` | — | ✓ | ✓ | ✓ | LoRA alpha |
| `--num-train-epochs` | float | S/ES `3`；T `1` | — | ✓ | ✓ | ✓ | 训练轮数 |
| `--max-steps` | int | S/ES 框架默认；T `100` | — | ✓ | ✓ | ✓ | 最大优化步数 |
| `--per-device-train-batch-size` | int | `1` | — | ✓ | ✓ | ✓ | 每设备训练批量 |
| `--gradient-accumulation-steps` | int | `8` | — | ✓ | ✓ | ✓ | 梯度累积步数 |
| `--learning-rate` | float | S/ES `1e-4`；T `1e-5` | — | ✓ | ✓ | ✓ | 学习率 |
| `--logging-steps` | int | S/ES `5`；T `1` | — | ✓ | ✓ | ✓ | 日志间隔 |
| `--save-steps` | int | `200` | — | ✓ | ✓ | ✓ | checkpoint 间隔 |
| `--save-total-limit` | int | `2` | — | ✓ | ✓ | ✓ | 最多保留 checkpoint 数 |
| `--gradient-checkpointing` / `--no-gradient-checkpointing` | bool | true | — | ✓ | ✓ | ✓ | 梯度检查点 |
| `--torch-dtype` | string | `bfloat16` | — | ✓ | ✓ | ✓ | Swift/EasyDistill-Swift 模型或 TRL student dtype |

## Swift 专属参数（2）

| 参数 | 类型 | 默认值 | E | S | T | ES | 说明 |
| --- | --- | --- | :-: | :-: | :-: | :-: | --- |
| `--tuner-type` | string | `lora` | — | ✓ | — | ✓ | ms-swift tuner 类型 |
| `--max-length` | int | `2048` | — | ✓ | — | ✓ | SFT 最大序列长度 |

## TRL 白盒蒸馏专属参数（9）

| 参数 | 类型 | 默认值 | E | S | T | ES | 说明 |
| --- | --- | --- | :-: | :-: | :-: | :-: | --- |
| `--lora-dropout` | float | `0.05` | — | — | ✓ | — | Student LoRA dropout |
| `--lora-enabled` / `--no-lora-enabled` | bool | true | — | — | ✓ | — | 是否使用 LoRA |
| `--target-modules` | CSV | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` | — | — | ✓ | — | LoRA 目标模块 |
| `--max-completion-length` | int | `256` | — | — | ✓ | — | 教师生成 completion 的最大长度 |
| `--bf16` / `--no-bf16` | bool | true | — | — | ✓ | — | TRL bf16 训练 |
| `--beta` | float | `0.5` | — | — | ✓ | — | 蒸馏损失权重 |
| `--teacher-torch-dtype` | string | `bfloat16` | — | — | ✓ | — | Teacher 权重 dtype |
| `--trust-remote-code` / `--no-trust-remote-code` | bool | true | — | — | ✓ | — | Student 是否信任模型仓库代码 |
| `--teacher-trust-remote-code` / `--no-teacher-trust-remote-code` | bool | true | — | — | ✓ | — | Teacher 是否信任模型仓库代码 |

TRL 同时接受教师生成参数表中的 `--temperature`。

## 模型、数据与分布式参数（9）

| 参数 | 类型 | 默认值 | E | S | T | ES | 说明 |
| --- | --- | --- | :-: | :-: | :-: | :-: | --- |
| `--student` / `--model` | URI/path | 必填 | — | ✓ | ✓ | ✓ | 本地、`hf://` 或 `ms://` Student 权重 |
| `--teacher` | URI/path | 必填 | — | — | ✓ | — | 本地、`hf://` 或 `ms://` 白盒 Teacher 权重 |
| `--dataset` / `--data` | URI/path | 必填或配置提供 | — | ✓ | ✓ | — | Swift SFT 数据或 TRL prompts |
| `--resume` / `--no-resume` | bool | false | — | ✓ | ✓ | ✓ | 从输出目录最新 checkpoint 恢复 |
| `--num-processes` / `--nproc-per-node` | int | `1` | — | ✓ | ✓ | ✓ | 单机训练进程/GPU 数 |
| `--distributed-strategy` | enum | `zero3` | — | — | ✓ | — | `fsdp2`、`zero1`、`zero2` 或 `zero3` |
| `--accelerate-config` | path | 无 | — | — | ✓ | — | 自定义 Accelerate 配置，覆盖 strategy |
| `--main-process-port` | int | `29500` | — | ✓ | ✓ | ✓ | 分布式 rendezvous 端口 |
| `--device` | int | `0` | — | ✓ | ✓ | ✓ | 单进程使用的逻辑 GPU |

## API 蒸馏（`distill`）参数

`refina distill ...` 会先把短参数改写成 `refina --engine distill ...`：
`--teacher` → `--teacher-model-id`，`--data` → `--input`，`--epochs` →
`--num-train-epochs`，裸的 `org/name` 学生会补成 `hf://org/name`；
`--output` 没给时是 `<runs>/<project>/<name>`（`<runs>` 取 `REFINA_RUNS_DIR`，
否则可写的 `/workspace/runs`，再否则 `./runs`）。其余参数原样传下去。

`distill` 接受全局运行参数、数据集参数（`--dataset-*`）、`--run-id`、
`--work-dir`、`--model-cache-dir`、`--model-revision`、`--resume`、`--device`，
以及下表的参数。表里「配置路径」是参数写入的 `--config` 位置，
`--set` 用同样的路径。

| 参数 | 类型 | 默认值 | 配置路径 | 说明 |
| --- | --- | --- | --- | --- |
| `--input` | dataset | 必填 | `dataset.input_path` 可代替 | 种子 prompt，本地路径或 `hf://<owner>/<name>` 等 URI |
| `--student` | path | 必填 | — | 学生权重：本地路径、`hf://`、`ms://` |
| `--teacher-base-url` | string | `https://developer.amd.com.cn/radeon/api/v1` | `teacher.base_url` | OpenAI 兼容的老师接口 |
| `--teacher-model-id` | string | `DeepSeek-V4.1-Flash` | `teacher.model` | 老师模型名，必须是输出文本的模型 |
| `--teacher-api-key` | string | 无（必填，建议用 `TEACHER_API_KEY`） | — | 不写进 `config.resolved.yaml` 和日志 |
| `--system-prompt` | string | 无 | `teacher.system_prompt` | 作为第一条 system 消息插到每条 prompt 前 |
| `--temperature` | float | 0.7 | `teacher.temperature` | 老师采样温度 |
| `--max-tokens` | int | 4096 | `teacher.max_tokens` | 老师单条回答上限 |
| `--max-workers` | int | 2 | `teacher.max_workers` | 并发请求数 |
| `--keep-truncated` | bool | false | `filter.keep_truncated` | 保留 `finish_reason=length` 的回答 |
| `--keep-reasoning` | bool | false | `filter.keep_reasoning` | 把 `reasoning_content` 以 `<think>…</think>` 拼在回答前 |
| `--samples` | int | 0 | `samples.count` | 留出最后 N 条 prompt，训完写 `samples.jsonl` |
| `--merge` | bool | false | `merge` | LoRA 合并后的完整权重写到 `merged/` |
| `--lora-enabled` | bool | true | `lora.enabled` | `--no-lora-enabled` 走全参训练 |
| `--lora-rank` | int | 16 | `lora.r` | |
| `--lora-alpha` | int | 32 | `lora.lora_alpha` | |
| `--lora-dropout` | float | 0.05 | `lora.lora_dropout` | |
| `--target-modules` | csv | q/k/v/o/gate/up/down | `lora.target_modules` | |
| `--num-train-epochs` | float | 1 | `sft.num_train_epochs` | |
| `--max-steps` | int | 无 | `sft.max_steps` | 设了就覆盖 epoch 数 |
| `--per-device-train-batch-size` | int | 4 | `sft.per_device_train_batch_size` | |
| `--gradient-accumulation-steps` | int | 4 | `sft.gradient_accumulation_steps` | |
| `--learning-rate` | float | 1e-4 | `sft.learning_rate` | |
| `--max-length` | int | 2048 | `sft.max_length` | prompt + 回答的 token 上限 |
| `--logging-steps` | int | 1 | `sft.logging_steps` | `metrics.jsonl` 的写入间隔 |
| `--save-steps` | int | 200 | `sft.save_steps` | checkpoint 间隔 |
| `--save-total-limit` | int | 2 | `sft.save_total_limit` | |
| `--gradient-checkpointing` | bool | true | `sft.gradient_checkpointing` | |
| `--bf16` | bool | true | `sft.bf16` | 看不到 GPU 时自动改用 float32 |
| `--torch-dtype` | string | `bfloat16` | `model_init.torch_dtype` | |
| `--trust-remote-code` | bool | true | `model_init.trust_remote_code` | |
| `--project` | string | `refina` | — | 运行目录的项目层 |
| `--name` | string | 运行 ID | — | 运行目录名；`--resume` 靠它找到上次的目录 |
| `--upload` | string | 有 `--report-url` 时 `presigned`，否则 `none` | `upload.backend` | 结果上传后端 |
| `--report-url` | string | 无 | — | 上报和签名服务，约定见 [`upload-contract.md`](upload-contract.md) |
| `--report-token` | string | 无 | — | 上报 token，建议用 `REFINA_REPORT_TOKEN`；不写进日志 |

只能用 `--set` 改的项：`teacher.timeout`（300 s）、`teacher.max_attempts`（5）、
`teacher.rate_limit_budget`（单条请求在 429 上最多等 900 s）、
`teacher.probe_budget`（启动探测最多等 120 s）、`teacher.max_failed_ratio`（0.1）、
`filter.min_chars`（2）、`samples.max_new_tokens`（512）、
`upload.metrics_every`（10）、`upload.checkpoint_every`（0，不传 checkpoint）、
`upload.cancel_budget`（4 s）。

运行目录已经存在且不为空时，不加 `--resume` 会以退出码 2 结束；老师 key、
模型名和限流都在下载任何东西之前检查。

## 配置优先级

从低到高：

```text
内置默认值
  < --config
  < --config-json
  < --set
  < 一级 CLI 参数 / 对应环境变量
```

一级参数只在用户显式传入或对应环境变量存在时覆盖配置。未传一级参数时，
不会覆盖 `--config-json` 或 `--set` 中的值。

## 无外部配置文件示例

### EasyDistill

```bash
refina --engine easydistill \
  --teacher-base-url http://teacher:8000/v1 \
  --teacher-model-id Qwen3.5-27B \
  --input hf://organization/seed-dataset \
  --output /output/sft.jsonl \
  --temperature 0.7 --max-tokens 512 --max-workers 4
```

### Swift

```bash
refina --engine swift \
  --student /models/Qwen3-0.6B \
  --dataset /data/sft.jsonl \
  --output /output/swift \
  --lora-rank 8 --lora-alpha 32 \
  --num-train-epochs 3 --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 --learning-rate 1e-4 \
  --max-length 2048
```

### TRL

```bash
refina --engine trl \
  --teacher /models/Qwen3.8-27B \
  --student /models/Qwen3.5-0.8B \
  --dataset /data/prompts.jsonl \
  --output /output/trl \
  --num-processes 6 --distributed-strategy zero3 \
  --max-steps 100 --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 --learning-rate 1e-5 \
  --temperature 1.0 --beta 0.5 \
  --lora-rank 8 --lora-alpha 32
```

### EasyDistill-Swift

```bash
refina --engine easydistill-swift \
  --teacher-base-url http://teacher:8000/v1 \
  --teacher-model-id Qwen3.5-27B \
  --input /data/seed.jsonl \
  --student /models/Qwen3-0.6B \
  --output /output/easydistill-swift \
  --temperature 0.7 --max-tokens 1024 --max-workers 4 \
  --lora-rank 8 --lora-alpha 32 \
  --num-train-epochs 3 --learning-rate 1e-4 --max-length 2048
```

`--set dotted.path=value` 只用于尚未提升为一级参数的框架选项，例如：

```bash
refina --engine trl ... \
  --set trl.weight_decay=0.01 \
  --set trl.lr_scheduler_type=cosine
```
