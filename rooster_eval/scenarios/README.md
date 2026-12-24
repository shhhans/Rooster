# Eva 真实冻结班表 120h 场景 Fixtures（Issue #23, Slice 2A）

本目录存放从 Eva 静态沙盒初态库**只读提取**并固化入仓的 6 个真实冻结时刻 120h（5 天）前瞻规划场景。Eva A–C 的历史和班表均来自源库；Eva D–F 在保留真实记录的同时，使用确定性的 Instinctive Sleeper 补齐近期睡眠历史。随后在不回退上述 16 条 `user` 历史睡眠与 `#48` 合成历史的前提下，从归档原 `kernel.db` 只读提取 16 条活跃 `title='commute'`（`retracted=0`）通勤时段，按时间窗口注入各场景的 `duties` / `tail_window.duties`（`kind='commute'`）。

## 源数据与只读提取

- 历史/班表源库：`.timeline_kens/evaluation-initial-2026-11.db`
  SHA256 `8406095cbe290bf4ed0d084abac10849e98c1a7a88c61141fd6c7a16567b094a`
- 通勤源库（归档原件，只读打开，不入仓）：
  `D:/Archives/Rooster/20261124-230726/files/D/Coding/Projects/Rooster-main/.timeline_kens/kernel.db`
  SHA256 `8da1dd140ca17186244b7aa1f0ae0ac045b685fbd621ecb78937ef0d669a9efa`
  含 47 条 `commute` 行（31 条已撤回，16 条活跃）；提取器按有效事件过滤后只读取得全部 16 条，按 `[t0, t0+120h)` 与 `[t0+120h, t0+144h)` 窗口注入对应场景。
- 提取器打开源库使用 SQLite 只读 URI（`file:...?mode=ro`），**绝不修改源库**；源库 SHA256 不匹配时显式报错（`--expected-sha256`，默认即上述初态库哈希）。
- `.db` 文件永不入仓（`.gitignore` 已排除）；单元测试一律使用临时构造的合成 SQLite 库验证提取器行为，与本目录 fixtures 的真实来源互不影响。

重新提取（需要本机存在源库；其余所有测试与 Mock/Dry-Run 均不依赖 .db）：

```powershell
conda activate 205agent
python -m rooster_eval.ablation extract `
  --source-db <path-to>/evaluation-initial-2026-11.db `
  --output-dir rooster_eval/scenarios
```

## 六个冻结时刻（覆盖 HKG↔LHR、HKG↔SYD、HKG↔PEK）

| 场景 | 时刻 | 时刻标签 | 路线族 | 说明 |
| --- | --- | --- | --- | --- |
| `eva-a-lhr-outbound-20261112T1300Z` | 2026-11-12T13:00Z（21:00 HKG） | A | HKG-LHR | 0255 夜航去程 + 0250 回程均落在 120h 窗口内，历史含两段碎片化起飞前小睡 |
| `eva-b-lhr-return-prep-20261114T1200Z` | 2026-11-14T12:00Z（12:00 London） | B | HKG-LHR | 两段 LHR 之间的伦敦下午，5.8h 后 0250 红眼回程起飞 |
| `eva-c-syd-outbound-20261118T0400Z` | 2026-11-18T04:00Z（12:00 上海） | C | HKG-SYD | 完整出发前规划时刻，0139 去程 20.75h 后起飞、0138 回程落在窗口内 |
| `eva-d-syd-arrival-20261119T1100Z` | 2026-11-19T11:00Z（22:00 Sydney） | D | HKG-SYD | 0139 落地悉尼当天，24.3h 自由恢复窗口后回程起飞 |
| `eva-e-syd-return-recovery-20261120T1200Z` | 2026-11-20T12:00Z | E | HKG-SYD | 锚定在 0138 回程航段进行中，落地后整个恢复视界可规划 |
| `eva-f-pek-short-turn-20261130T0500Z` | 2026-11-30T05:00Z（13:00 HKG） | F | HKG-PEK | 当日 HKG-PEK-HKG 短停：0386 刚落地，0391 于 t0+45min 起飞 |

锚点与父规格理解性测评审阅文档（`docs/evaluation-understanding-review.md` 冻结时刻 A–F）一致。

## Fixture 结构（schema `rooster-eval-scenario-v1`）

- `reference_time_utc`（t0）、`horizon_hours: 120.0`、`tail_extension_hours: 24.0`
- `profile`：Eva 的用户档案（home_timezone=Asia/Shanghai、preferred_sleep_start_hour=23、habit_wake_local=07:00、sleep_need_hours=8）
- `history`：`end <= reference_time_utc` 可见性契约下的真实睡眠历史，以及 D–F 中 `source: synthetic_pre_t0` 标记的模型推演睡眠；尚未结束的真实睡眠整条隐藏
- `duties`：与 `[t0, t0+120h)` 相交的不可移动班表（flight/duty 以及注入的 commute，完整跨度保留；规划视图不含任何 start ≥ t0+120h 的班表，防未来泄漏）
- `tail_window`：`[t0+120h, t0+144h)` 的真实不可移动班表（含落在尾窗或跨尾窗边界的 commute），仅用于 24h Tail Extension 评估，不进入规划视图
- `source`：初态库名与 SHA256；`provenance`：历史事件数、最后一条历史结束时刻、t0 前历史空窗小时数、注入的 `commute_event_count` / `commute_tail_count` 与 `commute_source_db_sha256`；合成场景另记录 `synthetic_pre_t0_count` 与 `synthesized_from_utc`
- `fixture_sha256`：内容指纹（canonical JSON，剔除本字段后哈希），加载时校验防篡改

## 数据边界与合成历史

- 源库实际睡眠观测止于 2026-11-18 07:00（上海本地），D/E/F 原始观测空窗分别为 36h/61h/294h。提取器从最后一条真实睡眠结束时刻向前推演，避开中间真实 Duty；每段边界向内规整至分钟，并用规整结果继续推演。D/E/F 分别含 1/2/12 段合成历史，补齐后的 t0 前空窗约为 12.72h/14.65h/11.82h。模型推演不代表真实观测。
- 已只读核查归档原 `kernel.db`（SHA256 `8da1...9efa`）：`schedule` 轨道含 10 条 flight、6 条 duty 与 47 条 commute（其中 16 条活跃、31 条已撤回），无 `commitment` 行。16 条活跃 commute 已只读提取并按窗口注入各场景（A 4 / B 4+尾窗 2 / C 4 / D 3 / E 1 / F 1），`kind='commute'` 在 Layer 2/3 中与 Duty 同级作为不可睡眠硬约束并排除出非值勤清醒集 `M`；`app/services/commute.py` 的 DB 写入契约与 schema 零迁移。提取器继续支持带 `end_utc` 的 commitment/commute 行并有合成库测试覆盖。
- 注入 commute 不改变任何既有历史：初态库的 16 条 `user` 历史睡眠及 D–F 的 `#48` 合成历史原样保留，不回退历史预热；`source.db_sha256` 仍指向初态库，通勤来源通过 `provenance.commute_source_db_sha256` 记录。
- 源库无 location 轨道事件：waking-quality 的本地白天窗口（w_local）按档案 home_timezone（Asia/Shanghai）计算，跨时区航段不做位置推断（不合成任何事件）。该约束对所有臂一致，不影响臂间对比的有效性。
- 库内 76 条 baseline 睡眠建议（proposed/planned）不进入 fixture：臂自产睡眠方案，建议不是不可移动承诺。
- 睡眠模型输出是模型计算结果，不是临床疲劳或适任判断。

## 运行韧性契约（Issue #27）

基于本目录 fixtures 的 `run` 子命令具备以下运行韧性（完整契约见仓库 `README.md` 的"离线消融测评"一节与 `rooster_eval/ablation/runner.py` 模块文档）：

- `traces.jsonl` 逐样本原子追加（线程锁 + `flush()` + `os.fsync()`），中断不丢已完成样本；目录防误覆盖（非空 `traces.jsonl` 拒绝启动，`--resume` / `--overwrite` 显式选择，二者互斥）。
- `--resume` 跳过最新记录非 `provider_error` 的样本（真实模型输出绝不重抽），默认重跑 `provider_error` 并把新结果追加至文件末尾；`--skip-provider-errors` 严格全跳过。
- `--resume` 按行强校验实验指纹（`mode`/`provider`/`model`/`max_rounds`/`tail_trigger_minutes`/`fixture_sha256`，即每行 `run`、`run.config`、`run.fingerprints` 中的持久化字段）与 `git_commit`（`--allow-commit-mismatch` 显式放行并留痕）。
- `--concurrency`（默认 3）有界并发执行 LLM 单元，`instinctive` 基准逐场景单线程预计算复用；报告按 `(scenario_id, arm, sample_index)` 取最后一条去重、稳定排序，并发与串行同数据产出一致。
- `progress.json` 原子覆写实时进度；stderr 逐样本进度行；MiniMax 默认超时 240s，瞬态错误有限次退避重试，单轮诚实记录 `attempts`。
