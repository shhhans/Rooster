# Rooster

本仓库包含班表与睡眠事件的本地持久化时间线、班表解析、睡眠生理模型及反应式排程 HTTP 接口。前端位于独立仓库 `D:\Coding\Projects\Coflight-rooster-integration`。

使用 Conda 环境 `205agent`。安装运行依赖后启动：

```powershell
conda activate 205agent
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

班表预览需要配置 `MINIMAX_API_KEY`，用户确认后才会保存至时间线。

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
