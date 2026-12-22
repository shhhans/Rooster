# Rooster agent instructions

开发、测试和运行本项目时，请使用 Conda 环境 `205agent`。

在执行 Python、pytest、FastAPI 或依赖管理命令前，先激活该环境，例如：

```powershell
conda activate 205agent
```

## Agent skills

### Issue tracker

Issues and specs are tracked in GitHub Issues (`shhhans/Rooster`) via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical five-role triage vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at repo root). See `docs/agents/domain.md`.

### Testing standard

Before adding, modifying, or reviewing any test, fixture, marker, or CI workflow, read `TESTING.md` and report the exact verification command and result in the PR.

