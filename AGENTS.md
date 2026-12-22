# Rooster agent instructions

开发、测试和运行本项目时，请使用 Conda 环境 `205agent`。

在执行 Python、pytest、FastAPI 或依赖管理命令前，先激活该环境，例如：

```powershell
conda activate 205agent
```

## 本地数据与环境约定

- **时间线数据库**：未设置环境变量时，默认路径为**启动后端时的当前目录**下的 `.timeline_kens/kernel.db`；通过环境变量 `ROOSTER_TIMELINE_DB` 可指定其他数据库文件。
- **测评沙盒初态库** `.timeline_kens/evaluation-initial-2026-11.db`：**只读，先复制再运行**。需要模拟真实运行时，先复制一份副本，再把 `ROOSTER_TIMELINE_DB` 指向副本路径后启动后端或跑测评，严禁直接写入初态库。
- 同一会话中切换数据库时，先停止后端，再修改或清除 `ROOSTER_TIMELINE_DB` 并重启后端。数据库文件是本地数据，**严禁提交任何 `.db` 文件**。
- **`MINIMAX_API_KEY`**：班表预览（LLM 解析）所需；密钥只存于环境变量或本地配置，**严禁提交任何密钥**。
- **仓库边界**：本仓库仅含后端（FastAPI 服务、生理模型、测评工具）；面向用户的前端位于独立仓库。仓库内唯一的前端代码是 `web/physiology-panel/` 下的只读可视化面板。

## Agent skills

### Issue tracker

Issues and specs are tracked in GitHub Issues (`shhhans/Rooster`) via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical five-role triage vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at repo root). See `docs/agents/domain.md`.

### Testing standard

Before writing a spec (/to-spec), adding, modifying, or reviewing any test, fixture, marker, or CI workflow, read `TESTING.md` and report the exact verification command and result in the PR.
