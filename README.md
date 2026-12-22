# Rooster

本仓库包含班表与睡眠事件的本地持久化时间线、班表解析、睡眠生理模型及反应式排程 HTTP 接口。前端位于独立仓库 `D:\Coding\Projects\Coflight-rooster-integration`。测试分层、夹具与运行标准见根目录 [TESTING.md](TESTING.md)。

使用 Conda 环境 `205agent`。安装运行依赖后启动：

```powershell
conda activate 205agent
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

班表预览需要配置 `MINIMAX_API_KEY`，用户确认后才会保存至时间线。

## Physiology & Schedule Visualization Panel

The repository ships a standalone read-only dashboard (`web/physiology-panel/`) that renders the exported `rooster-panel-v1` snapshot (ADR-0004): five synchronized tracks on one 15-minute lattice (schedule swimlanes, UMP alertness & homeostasis, feasibility sweep, Slow-Debt recovery, circadian phase shift), a cross-track crosshair with a monospace readout bar, per-block diagnostic cards, and bilingual `EN / 中文` labels. Serve it statically with zero backend:

```bash
cd web/physiology-panel
pnpm install && pnpm build
pnpm capture:screenshots   # regenerates the screenshots below (needs Edge or Chrome)
```

![Rooster Physiology & Schedule Panel — five synchronized tracks for Eva D (SYD arrival): Vanilla LLM vs Instinctive Sleeper with the Realized Sensitivity overlay, 144 h Recovery Tail and the cross-track crosshair locked at an off-duty waking point where the Vanilla LLM plan crosses the 340 ms line](docs/assets/physiology-panel-5-tracks.png)

_Figure 1 — Full five-track overview (Eva D · Vanilla LLM vs Instinctive Sleeper · Effective view · Realized Sensitivity dashed overlay · 144 h Recovery Tail · crosshair locked at +40 h, readout bar showing both arms' physiology)._

![Block diagnostics of the failing Eva A Vanilla LLM sample in Raw plan view: 2-column per-block cards with SOL, planned vs spontaneous duration, sleep efficiency, Cliff Margin, inertia buffer, PASS/FAIL badges and structured failure codes, plus the green-bordered scenario insight box](docs/assets/physiology-panel-diagnostics.png)

_Figure 2 — Block diagnostics + scenario insight (Eva A failing sample · Raw plan view · structured gate-failure codes with verbatim details)._

## 本地数据库

- 实际使用的数据库：`D:\Coding\Projects\Rooster-main\.timeline_kens\kernel.db`。未设置环境变量时，默认路径为**启动后端时的当前目录**下的 `.timeline_kens/kernel.db`。
- 测评沙盒初始数据库：`D:\Coding\Projects\Rooster-main\.timeline_kens\evaluation-initial-2026-11.db`，包含 Eva 的测评初始日程。模拟实际睡眠不代表真实记录。

`ROOSTER_TIMELINE_DB` 可指定后端使用的数据库。为保留可重复使用的沙盒初始状态，先复制一份，再启动后端：

```powershell
conda activate 205agent
Copy-Item 'D:\Coding\Projects\Rooster-main\.timeline_kens\evaluation-initial-2026-11.db' 'D:\Coding\Projects\Rooster-main\.timeline_kens\evaluation-run.db'
$env:ROOSTER_TIMELINE_DB = 'D:\Coding\Projects\Rooster-main\.timeline_kens\evaluation-run.db'
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

同一个 PowerShell 会话中切回实际数据库时，先停止后端，再执行 `Remove-Item Env:ROOSTER_TIMELINE_DB`，并从 `D:\Coding\Projects\Rooster-main` 启动后端。数据库文件为本地数据，不随 Git 提交。

## 离线消融测评（rooster_eval）

`rooster_eval` 是三臂（`instinctive` / `vanilla_llm` / `rooster_full`）离线消融测评工具，场景 fixture 由静态沙盒初态库只读提取固化（见 `rooster_eval/scenarios/README.md`）。CLI 入口：

```powershell
conda activate 205agent
python -m rooster_eval.ablation extract --source-db <path-to>/evaluation-initial-2026-11.db --output-dir rooster_eval/scenarios
python -m rooster_eval.ablation run --mode mock --output-dir <output-dir>
```

`run` 的产物全部写入 `--output-dir`：`traces.jsonl`（逐样本流式落盘）、`progress.json`（实时进度）与最终 `report.json` / `report.md`。没有独立的 `report` 子命令：报告只在全部样本完成后生成。

### 持续落盘与输出目录保护（Issue #27）

- 每完成一个 `(scenario, arm, sample)` 单元，立即在线程锁保护下向 `traces.jsonl` 原子追加一行完整 TraceRecord JSON，并执行 `flush()` + `os.fsync()`；中途中断（崩溃、断电）时所有已完成样本均已持久化。
- 未传 `--resume` 且输出目录已存在非空 `traces.jsonl` 时，直接报错拒绝覆盖，提示改用 `--resume` 或 `--overwrite`。
- `--overwrite` 清空 `traces.jsonl`、`progress.json`、`report.json`、`report.md` 后重新开始；`--resume` 与 `--overwrite` 互斥，同时传入直接报错。

### 断点续跑（--resume）

- 默认跳过所有已有样本中最新一条记录非 `provider_error` 的单元（`gate_passed`、`gate_failure`、`schema_error` 均为真实模型输出，绝不重抽，防选择偏差）；最新一条为 `provider_error` 的样本默认重跑，新结果追加至 `traces.jsonl` 末尾（保留完整审计历史，不原地改写旧行）。
- `--skip-provider-errors` 开启时严格跳过所有已有样本（含 `provider_error`）。
- 读取 `traces.jsonl` 时忽略纯空行；损坏/非法 JSON 行显式报错并带行号，绝不静默丢数据。
- 实验指纹强校验：`mode`、`provider`、`model`、`max_rounds`、`tail_trigger_minutes`、`fixture_sha256` 任一与已有 traces 不一致立即报错拒绝混拼；`git_commit` 默认也要求一致，`--allow-commit-mismatch` 显式放行时向 stderr 打印告警并在 `report.json` 记录 `commit_mismatch_allowed: true` 与 `observed_git_commits`。
- 最终报告按 `(scenario_id, arm, sample_index)` 取最后一条记录去重并稳定排序；`report.json` 记录 `resumed`（bool）与 `total_trace_lines`（int，含历史重跑行的原始记录行数）。

### 有界并发与实时进度

- `--concurrency <N>` 默认 `3`，范围 `>= 1`（`0` 报错；`1` 退回严格串行）。先单线程计算各场景确定性 `instinctive` 基准并复用，再以独立 `(scenario, arm, sample)` 为单元并发执行 LLM 任务；单个 `rooster_full` 样本内部 Round `0 → 1 → 2` 保持串行。报告按稳定排序产出，并发与串行在同数据下结果一致。
- stderr 每完成一个样本立即打印并 flush 一行进度，例如 `[12/54] eva-b-... | rooster_full | s=1 | pass (rounds=2, 87.4s) | elapsed=14m12s`。
- `progress.json` 每完成一个样本（以及 `--resume` 跳过初始化后）通过临时文件 + `flush()` + `os.fsync()` + `os.replace()` 原子更新，记录 `completed`、`total`、`by_arm`、`by_scenario`、`status_counts`（`passed` / `gate_failure` / `schema_error` / `provider_error` 等）、`elapsed_seconds`、`resumed`、`updated_at`；重跑替换的 `provider_error` 不重复计数。

### 超时与传输重试（live 模式）

- `MINIMAX_TIMEOUT_SECONDS` 默认 `240` 秒（环境变量与构造参数仍可覆盖）。
- 传输层有限次指数退避重试：默认最多重试 2 次（单轮最多 3 次尝试），退避 `2s → 6s` 加微小抖动；`MINIMAX_MAX_RETRIES`、`MINIMAX_RETRY_BACKOFF_SECONDS`、`MINIMAX_RETRY_JITTER_SECONDS` 可覆盖（测试中可设 0 加速）。
- 仅瞬态错误重试（读/连超时、SSL EOF、连接重置、HTTP 429/500/502/503/504）；`400`/`401`/`403` 等非瞬态客户端错误首次尝试立即失败。
- trace 单轮记录诚实记录 `attempts`（旧记录缺省按 1 兼容）；重试耗时计入该轮 `latency_ms`，失败重试不隐藏、不虚报失败轮 token。

运行消融测评测试：

```powershell
conda activate 205agent
$env:ROOSTER_IMPORT_PATH = 'app.invocation'
$env:ROOSTER_RESET_FN = 'app.invocation.reset_isolated_db'
python -m pytest tests/test_eval_ablation_cli.py tests/test_eval_ablation_runner.py tests/test_eval_ablation_reports.py tests/test_eval_ablation_resilience.py tests/test_eval_ablation_provider_retry.py -q
```

测评试跑一律输出到临时目录，不污染仓库；严禁提交 `.db` 文件或任何密钥。

## Layer 1 生理模型

默认主力内核为 UMP（Ramakrishnan 2016b）+ Vital-Lopez (2021)（SLEEP 44(5):zsaa263），含方案 B' 抗漂移睡眠债渐近线：`pipeline` 默认在轨迹逐行真实产出 UMP 字段（`ump_S_ms`、`ump_debt`、`ump_alertness_ms`、`ump_sol_min`、`ump_phase_offset_hours`），同时保留旧 `S`/`C`/`inertia` 兼容字段；`kernel='dbb84'/'ba99'/'pr07'` 为显式研究对照切换入口。相位注入以用户习惯作息的 Forger99 驯化平衡轨为基线（`entrained_baseline`）：无跨时区/无相移时 `delta_phi(t) ≡ 0`，产品路径严格 100% 退化为原版 Vital-Lopez (2021)；真实跨时区旅行按经典 jet-lag 符号（东飞 < 0、西飞 > 0）输出非零偏移。软可行性层以共享行构建器产出连续指标，并生成结构化软告警（`soft_issues`）与综合状态（`soft_status`），复盘结果以顶层 `soft_advisories` 真实消费；硬阈值报告语义不变。公式、相位锚定与数值锚点见 `docs/ump-vl2021-kernel.md`，对照基准见 `benchmarks/ump_vl2021_comparison.py`。Issue #13 校准（Layer 2 主源审计）：时钟原点取 `CIRCADIAN_ORIGIN_HOURS = 5.0`（C 峰 06:30、谷 22:30 本地时），并把 16w/8s 稳态的 07:00 醒来状态精确钉在 `d0 = L0/U`（方案 B' 闭式 `d_sleep ≈ -1.0563`），使充分休息的 23:00 入睡自发时长回到论文校准的 8.00 h（旧渐近线 + 旧原点仅 6.11 h；仅修原点为 ≈ 6.87 h）。

运行测试：

```powershell
conda activate 205agent
pip install -r requirements-dev.txt
$env:ROOSTER_IMPORT_PATH = 'app.invocation'
$env:ROOSTER_RESET_FN = 'app.invocation.reset_isolated_db'
python -m pytest tests -q
```

睡眠模型输出是模型计算结果，不是临床疲劳或适任判断。
