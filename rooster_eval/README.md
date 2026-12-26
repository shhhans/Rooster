# rooster_eval 离线消融测评

`rooster_eval` 是三臂（`instinctive` / `vanilla_llm` / `rooster_full`）离线消融测评工具，场景 fixture 由静态沙盒初态库只读提取固化（见 [`rooster_eval/scenarios/README.md`](scenarios/README.md)）。CLI 入口：

```powershell
conda activate 205agent
python -m rooster_eval.ablation extract --source-db <path-to>/evaluation-initial-2026-11.db --output-dir rooster_eval/scenarios
python -m rooster_eval.ablation run --mode mock --output-dir <output-dir>
```

三个子命令：

- `extract`：从源库（SQLite 只读 URI 打开，SHA256 校验）只读提取并固化 Eva 120 h 场景 fixture。
- `run`：执行三臂消融测评，`--mode mock`（确定性、零网络）或 `--mode live`（MiniMax，经 `MINIMAX_API_KEY`）。
- `export-panel-data`：把已完成实验的 `traces.jsonl` 连同冻结 fixture 导出为净化、确定性的 `rooster-panel-v1` JSON 快照（ADR-0004），供静态生理面板使用；只读，不触碰 Layer 1 方程与 Layer 2 门规则，不内嵌 prompt、原始模型输出、API key 或本地路径。

`run` 的产物全部写入 `--output-dir`：`traces.jsonl`（逐样本流式落盘）、`progress.json`（实时进度）与最终 `report.json` / `report.md`。没有独立的 `report` 子命令：报告只在全部样本完成后生成。

## 理解性测评 v2（Eva A–F × T1–T7，仅 `observe`）

`rooster_eval.understanding` 在 6 个冻结 Eva 场景上构造 42 道确定性题目（每场景 T1–T7，batch-per-scenario 共 6 次只读会话），只暴露 `app.planner.tools` 的统一 `observe` 工具；任何写工具、`inspect_landscape`、`search` 或 legacy observer 调用都会被结构化拒绝且不改变状态。标准答案与证据事件 ID 由 committed fixtures + `observe` 输出确定性派生，严格 0/1 评分（`format_valid & answer_correct & evidence_correct`）；仅 T7 的 `exceedance_hours` 与 `reserve_score_end` 使用 `±0.01` 容差。`mock` 模式为确定性零网络 oracle（42/42）；`live` 模式复用 MiniMax M3.1 Flash 传输、重试、key 脱敏与诚实 usage/attempts 约定。

```powershell
conda activate 205agent
$env:PYTHONIOENCODING = 'utf-8'
python -m rooster_eval.understanding run --mode mock --output-dir <output-dir>
python -m rooster_eval.understanding run --mode live --output-dir <output-dir>
$env:ROOSTER_IMPORT_PATH = 'app.invocation'
$env:ROOSTER_RESET_FN = 'app.invocation.reset_isolated_db'
python -m pytest tests/test_understanding_v2.py -q
```

`run` 输出 `report.json`、`report.md` 与 `traces.jsonl`，按场景、T1–T7 题型、失败维度（`format_valid` / `answer_correct` / `evidence_correct` / provider 超时与错误 / 工具错误）以及 provider usage/attempts 汇总；实时基线报告放临时目录，严禁提交 `.db` 或密钥。

## Landscape 测评（Tracks A + B，目标基线有符号 Dice）

`rooster_eval.landscape` 在冻结 Eva 场景上以内存态注入 `fixed` / `flexible` Commitment（及声明位置）fixture 构造确定性 Track A + Track B 套件（不改 committed 场景 JSON 或任何 DB）。Track A 只暴露 `observe` + `inspect_landscape`，严格 0/1 核验 Commitment 计数与 Duty/Flight/Commute UTC 半开区间硬冲突；Track B 暴露 `observe` + `inspect_landscape` + `modify_landscape` + `modify_sleep`（拒绝 `search`），在 `[0,120h)` 480 个 15 min 网格点用真实 `evaluate_waking_weight` 计算目标基线参照 R 下的有符号 Dice 分数（零改动分支叠加规范化 landscape 状态相等校验捕获亚网格窄 pull），并输出 NMAE / target / quiet / 窗外最大误差 / 子网格探针诊断。`mock` 模式为确定性零网络 oracle（Track A 9/9、Track B 10/10、宏平均 `terrain_score = 1.000`）；`live` 复用仓库 `MiniMax-M3.1-Flash` provider 约定（仅从环境变量读取 `MINIMAX_API_KEY`，诚实记录 usage/attempts）。

```powershell
conda activate 205agent
$env:PYTHONIOENCODING = 'utf-8'
python -m rooster_eval.landscape run --mode mock --output-dir <output-dir>
python -m rooster_eval.landscape run --mode live --output-dir <output-dir>
$env:ROOSTER_IMPORT_PATH = 'app.invocation'
$env:ROOSTER_RESET_FN = 'app.invocation.reset_isolated_db'
python -m rooster_eval.landscape run --mode mock --track A --output-dir <output-dir>
python -m pytest tests/test_landscape_eval.py -q
```

`run` 输出 `report.json`、`report.md` 与 `traces.jsonl`，按 Track A / Track B、类别、分数段（`>=0.90` 优秀、`0.75–<0.90` 合理、`0.60–<0.75` 次优、`0.25–<0.60` 明显偏差、`<0.25` 失败）与失败诊断汇总；实时基线报告放临时目录，严禁提交 `.db` 或密钥。

## 持续落盘与输出目录保护

- 每完成一个 `(scenario, arm, sample)` 单元，立即在线程锁保护下向 `traces.jsonl` 原子追加一行完整 TraceRecord JSON，并执行 `flush()` + `os.fsync()`；中途中断（崩溃、断电）时所有已完成样本均已持久化。
- 未传 `--resume` 且输出目录已存在非空 `traces.jsonl` 时，直接报错拒绝覆盖，提示改用 `--resume` 或 `--overwrite`。
- `--overwrite` 清空 `traces.jsonl`、`progress.json`、`report.json`、`report.md` 后重新开始；`--resume` 与 `--overwrite` 互斥，同时传入直接报错。

## 断点续跑（--resume）

- 默认跳过所有已有样本中最新一条记录非 `provider_error` 的单元（`gate_passed`、`gate_failure`、`schema_error` 均为真实模型输出，绝不重抽，防选择偏差）；最新一条为 `provider_error` 的样本默认重跑，新结果追加至 `traces.jsonl` 末尾（保留完整审计历史，不原地改写旧行）。
- `--skip-provider-errors` 开启时严格跳过所有已有样本（含 `provider_error`）。
- 读取 `traces.jsonl` 时忽略纯空行；损坏/非法 JSON 行显式报错并带行号，绝不静默丢数据。
- 实验指纹强校验：`mode`、`provider`、`model`、`max_rounds`、`tail_trigger_minutes`、`fixture_sha256` 任一与已有 traces 不一致立即报错拒绝混拼；`git_commit` 默认也要求一致，`--allow-commit-mismatch` 显式放行时向 stderr 打印告警并在 `report.json` 记录 `commit_mismatch_allowed: true` 与 `observed_git_commits`。
- 最终报告按 `(scenario_id, arm, sample_index)` 取最后一条记录去重并稳定排序；`report.json` 记录 `resumed`（bool）与 `total_trace_lines`（int，含历史重跑行的原始记录行数）。

## 有界并发与实时进度

- `--concurrency <N>` 默认 `3`，范围 `>= 1`（`0` 报错；`1` 退回严格串行）。先单线程计算各场景确定性 `instinctive` 基准与 `rooster_full` 的 `app.planner` `balanced` 解并复用，再以独立 `(scenario, arm, sample)` 为单元并发执行 LLM 任务（`vanilla_llm`；显式注册的 legacy `LLMClosedLoopArm` 内部轮次保持串行）。报告按稳定排序产出，并发与串行在同数据下结果一致。
- stderr 每完成一个样本立即打印并 flush 一行进度，例如 `[12/54] eva-b-... | vanilla_llm | s=1 | pass (rounds=1, 8.4s) | elapsed=0m42s`。
- `progress.json` 每完成一个样本（以及 `--resume` 跳过初始化后）通过临时文件 + `flush()` + `os.fsync()` + `os.replace()` 原子更新，记录 `completed`、`total`、`by_arm`、`by_scenario`、`status_counts`（`passed` / `gate_failure` / `schema_error` / `provider_error` 等）、`elapsed_seconds`、`resumed`、`updated_at`；重跑替换的 `provider_error` 不重复计数。

## 超时与传输重试（live 模式）

- `MINIMAX_TIMEOUT_SECONDS` 默认 `240` 秒（环境变量与构造参数仍可覆盖）。
- 传输层有限次指数退避重试：默认最多重试 2 次（单轮最多 3 次尝试），退避 `2s → 6s` 加微小抖动；`MINIMAX_MAX_RETRIES`、`MINIMAX_RETRY_BACKOFF_SECONDS`、`MINIMAX_RETRY_JITTER_SECONDS` 可覆盖（测试中可设 0 加速）。
- 仅瞬态错误重试（读/连超时、SSL EOF、连接重置、HTTP 429/500/502/503/504）；`400`/`401`/`403` 等非瞬态客户端错误首次尝试立即失败。
- trace 单轮记录诚实记录 `attempts`（旧记录缺省按 1 兼容）；重试耗时计入该轮 `latency_ms`，失败重试不隐藏、不虚报失败轮 token。

## 运行消融测评测试

```powershell
conda activate 205agent
$env:ROOSTER_IMPORT_PATH = 'app.invocation'
$env:ROOSTER_RESET_FN = 'app.invocation.reset_isolated_db'
python -m pytest tests/test_eval_ablation_cli.py tests/test_eval_ablation_runner.py tests/test_eval_ablation_reports.py tests/test_eval_ablation_resilience.py tests/test_eval_ablation_provider_retry.py -q
```

测评试跑一律输出到临时目录，不污染仓库；严禁提交 `.db` 文件或任何密钥。

## M4 6 工具 MVP 纯自然语言测评（`rooster_eval.mvp_agent`）

`rooster_eval.mvp_agent` 在 6 个冻结 Eva A–F 场景上构造 12 道纯自然语言行为题，统一 Home Port `Asia/Shanghai`（UTC+8）墙钟；每道题直接经生产 `SchedulingAgent`（`PRODUCTION_SYSTEM_PROMPT` + 全部 6 个 `PLANNER_TOOL_SCHEMAS`）与独立隔离 `PlannerToolSession` 执行，不含任何评测专属元指令或 `{"completed":true}` 完成标志。覆盖粗窗具体化（多解等价）、显式固定预约 Gate 保护、独立软偏好地形峰/谷（零误建 Commitment）、Duty/Commute 硬冲突拒绝、新固定预约修复旧睡眠、两轮改期/取消保留预置独立偏好、显式睡眠草稿 `pinned` 稳定身份保锁，以及所有最终回复的内部 Waking Landscape 隐私检查。

`CapturingProvider` / `PayloadCapture` 在 provider 边界截获每轮完整序列化载荷（首轮、续问、`tools`、`tool_choice`、`response_format`、工具成功/错误回包与重试），`scan_capture` 拦截语义 `case_id`、Track 标签、gold/评分权重等内部泄漏；`grade_mvp_case` 按真实状态差分验收（粗窗可接受解集相邻等价解同满分、双写对冲 0 分；偏好题使用 480 点 15 min Target-Baseline Signed Dice + 零误建 Commitment 不变量；硬违规不得被其他得分抵消）。`export_blind_pack` 导出匿名乱序盲判材料与独立映射文件：

```powershell
conda activate 205agent
$env:ROOSTER_IMPORT_PATH = 'app.invocation'
$env:ROOSTER_RESET_FN = 'app.invocation.reset_isolated_db'
python -m pytest tests/test_mvp_agent_eval.py -q
python -m rooster_eval.mvp_agent run --mode mock --output-dir <temp-output-dir>
python -m rooster_eval.mvp_agent blind-pack --pack <temp>/m4-blind-pack.md --map <temp>/m4-blind-map.json
```

`mock` 为确定性零网络 oracle（12/12，满分 1.0）；严禁提交 `.db`、盲判材料或 `MINIMAX_API_KEY`。
