# 测试速查（Testing quick reference）

本页是日常开发最常用的测试命令与隔离规范速查。环境：Conda `205agent`
（Python 3.11），依赖安装见仓库根 `README.md` 与 `requirements-dev.txt`。

## 本地常用命令

统一使用显式解释器路径（Windows）：

```bash
D:/Environments/Miniforge/envs/205agent/python.exe -m pytest <args>
```

跑 `tests/validation` 或涉及后端公共接口的用例前，需要设置两个环境变量
（`bash` 语法，PowerShell 用 `$env:` 同理）：

```bash
export ROOSTER_IMPORT_PATH=app.invocation
export ROOSTER_RESET_FN=app.invocation.reset_isolated_db
```

| 目的 | 命令 |
| --- | --- |
| 定向单测（单文件/单用例） | `python -m pytest tests/test_sleep_model_numerics.py -q` |
| 快测（排除慢用例） | `python -m pytest tests -m "not slow" --tb=short -q` |
| 慢测（仅慢用例） | `python -m pytest tests -m "slow" --tb=short -q` |
| 全量（单进程） | `python -m pytest tests --tb=short -q` |
| 全量（多进程并行，需 pytest-xdist） | `python -m pytest tests -n auto --dist worksteal --tb=short -q` |
| 并行快测（需 pytest-xdist） | `python -m pytest tests -n auto --dist worksteal -m "not slow" --tb=short -q` |
| 查看最慢用例 | `python -m pytest tests --durations=25 -q` |

安装 `pytest-xdist` 与 `ruff`（见 `requirements-dev.txt`；版本对齐
`pytest==9.1.1`）后即可使用 `-n auto --dist worksteal` 并行与 lint。已获批的
本机安装命令（205agent 已执行）：

```powershell
uv pip install --python D:/Environments/Miniforge/envs/205agent/python.exe pytest-xdist==3.9.0 ruff==0.17.8
```

## `@pytest.mark.slow` 分层

- 门槛：仅标注真正的重型用例——分钟级的重数值收敛（如 7 天步长减半收敛、
  逐分钟网格积分）、生理文献多条件基准（PR07/DBB84/Forger99 场景批量积分）、
  重端到端沙盒仿真（mock 模式多轮 runner 等）。
- 原则：**只分层、不弱化**。`slow` marker 不会删减、跳过或放宽任何断言与
  数值容差；全量 `pytest tests` 始终包含全部用例，且
  `fast 用例数 + slow 用例数 == 全量用例数`。
- 用法：函数级 `@pytest.mark.slow`、类级或文件级 `pytestmark = pytest.mark.slow`。
  快慢分界以基线 `--durations` 实测为准，避免把秒级用例误标为慢。
- 标记注册在 `pyproject.toml` 的 `[tool.pytest.ini_options]`（含
  `--strict-markers`，防止拼错 marker 名静默失效）。

## `@pytest.mark.provenance_platform_bound` 平台绑定用例

- 含义：bit-exact provenance / 1-ULP 平台绑定用例（冻结 trace 哈希与逐位
  解析 fixture 只能在冻结它的 Windows conda 工具链上复现；libm/scipy 二进制
  差异导致跨平台最后一位 ULP 不同）。断言与容差零改动，本机/冻结平台全量
  照常运行。
- Linux CI 车道排除这类用例（`-m "... and not provenance_platform_bound"`），
  当前共 14 项（首轮 CI 失败 10 项 + 第二轮不同 runner CPU 下位级翻转的 4 项，
  均在本机冻结工具链上全绿）：
  - `test_decoupling_baseline.py::test_frozen_case` 的 7 个平台敏感参数
    （`adapter_score_forecast`、`adapter_score_retrospective`、
    `evaluate_forecast_ongoing_session`、`evaluate_forecast_scenarios`、
    `evaluate_many`、`evaluate_retrospective`、`planning_candidates_order`）；
  - `test_melatonin_reference.py`：`test_synthesis_piecewise_and_boundary_semantics`、
    `test_fixture_files_are_complete_and_deterministic`；
  - `test_planning_melatonin_boundary.py::test_the_absent_diagnostic_leaves_the_legacy_evaluation_untouched`；
  - `test_melatonin_exogenous.py`：`test_zero_dose_trace_matches_pre_dose_build`、
    `test_integrated_component_path_zero_dose_golden`、
    `test_doses_outside_window_are_filtered_and_recorded`；
  - `test_issue7_entrainment_perf.py::test_batch_baseline_orbit_hours_matches_scalar_on_all_adjacent_midpoints`。
- 跨平台治理（平台无关 provenance 哈希 / fixture 重冻结）后续专项跟进：
  [shhhans/Rooster#35](https://github.com/shhhans/Rooster/issues/35)。

## 临时库隔离规范（红线）

- 严禁直接读写真实库 `D:\Coding\Projects\Rooster-main\.timeline_kens\kernel.db`
  与沙盒初态库 `evaluation-initial-2026-11.db`。
- 需要数据库的测试一律使用隔离存储，三选一：
  1. `EventStore(':memory:')` / `TimelineService(':memory:')`（纯内存）；
  2. `create_app(str(tmp_path / 'timeline.db'))`（pytest `tmp_path`，每用例独立）；
  3. `monkeypatch.setenv("ROOSTER_TIMELINE_DB", str(tmp_path / "kernel.db"))`
     后调用 `app.invocation.reset_isolated_db()`（公共接口层）。
- 沙盒测评试跑：先复制临时库，再通过 `ROOSTER_TIMELINE_DB` 指向临时路径；
  产物写入临时目录。严禁提交 `.db` 文件或 `MINIMAX_API_KEY`。
- pytest-xdist 多进程并行（`-n auto`）下每个 worker 是独立进程：以上三种
  隔离方式均为进程安全（内存库、独立 tmp_path、无共享默认路径）。不要让
  测试落到 `TimelineService()` 的默认路径 `<cwd>/.timeline_kens/kernel.db`，
  否则多 worker 会共享同一个 SQLite 文件。

## GitHub Actions CI 门控

`.github/workflows/ci.yml`（ubuntu-latest，Python 3.11，PR 与 `main` push
触发，PR 级并发取消，pip 缓存）提供两个分支保护聚合检查，名称固定：

| Job | 内容 |
| --- | --- |
| `checks` | 安装 `ruff`（版本钉死于 `requirements-dev.txt`）并运行 `ruff check .`（高信号错误类，见 `pyproject.toml` `[tool.ruff.lint]`） |
| `fast-test` | `pytest tests -n auto --dist worksteal -m "not slow and not provenance_platform_bound"` |
| `slow-test` | `pytest tests -n auto --dist worksteal -m "slow and not provenance_platform_bound"` |
| `test` | 轻量聚合 job（`needs: [fast-test, slow-test]`、`if: always()`），任一上游非 `success` 即失败 |

两个测试 job 均显式注入 `ROOSTER_IMPORT_PATH=app.invocation` 与
`ROOSTER_RESET_FN=app.invocation.reset_isolated_db`。CI 在干净 checkout 上
运行（无本地 `.timeline_kens/` 与沙盒初态库）；用例数核算：fast 874 +
slow 44 + provenance_platform_bound 10 == 全量 928。任何依赖本机文件路径的
用例都会在 CI 暴露并被视为缺陷修复，而不是跳过。
