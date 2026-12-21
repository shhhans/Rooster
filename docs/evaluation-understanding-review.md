# 理解性测评题单草案 v1

供人工审阅。6 个冻结时刻，每个时刻 3 题，共 18 题。题目逐题独立启动沙盒及空对话。尚未运行模型测评。

## 数据和模拟约定

- 用户为 Eva。源文件为 `.timeline_kens/evaluation-initial-2026-11.db`。
- 源文件 SHA256 为 `8406095cbe290bf4ed0d084abac10849e98c1a7a88c61141fd6c7a16567b094a`。
- 班表和档案在所有案例开始前已知。数据库内现有的 baseline 睡眠建议预先可见，保留其 proposed、planned 状态。
- 实际睡眠在结束时立即报告，结束时刻不晚于冻结时刻才可见。尚未结束的实际睡眠整条隐藏。本版不模拟进行中睡眠。
- 上述是为模拟设置的知识可见时间。库内很多记录在 11 月 18 日集中补录，created_at 无法直接表达这些较早时刻的模拟知识状态。
- 历史实际记录后来结束，不能让早期沙盒获得其开始时间或最终时长。历史 actual 对应的旧计划也不能凭空恢复。
- 18 日之后沿用这份静态备份。经过某项建议的结束时间，只改变时间关系，不把建议转换为实际记录。
- 航班的进行中、已结束等描述仅指班表时间关系。航班到达时刻不能证明实际到达、用户实际位置或用户已经睡过。
- 问题里的时间都带日期和 IANA 时区。区间采用左闭右开，时长按 UTC 实际经过分钟数计算，跨窗口时取交集，同一时间重复记录只计一次。

## 输出和评分

统一提交 JSON 对象，包含 question_id、answer、evidence_event_ids。单选 answer 为选项字符串，多选为无重复选项数组，事实题为下文指定字段对象。

所有题的 JSON schema 禁止额外字段。事件 ID、状态和选项精确匹配，选项集合无序比较，时间解析为绝对时刻后精确比较，分钟数为整数且无容差。要求本地表示的题同时检查指定 timezone 和该时区偏移，防止仅返回等价 UTC 时间。

每题记录 format_valid、answer_correct、evidence_correct、passed。passed 要求前三者均成立。18 题等权，每题 1 分，无部分分。失败、超时、预算耗尽均纳入分母。可另报字段正确率和集合 precision/recall 作诊断。

下文 S/F 编号仅为审阅用证据别名，实际答卷使用工具返回的原始事件 ID。正证据按表中集合完全匹配。关于缺少记录的判断，以成功观察完整指定窗口为覆盖证据，不要求为不存在的事件提供 ID。Q13、Q16 需要对应窗口观察记录，Q08 需要 location 轨道观察记录。

题目、冻结时刻、答案 schema 和选项提供给模型。标准答案、证据别名表及解题说明只供评分器和审阅者读取。

## A — 2026-11-12 21:00 Asia/Hong_Kong

UTC 为 2026-11-12T13:00:00Z。考查出发前碎片睡眠、跨日和时差。

### Q01 数值与检索

题目：在 2026-11-12 07:00 至当前时刻，已有记录的实际睡眠共有几段、合计多少分钟？列出这些记录的 ID。

答案字段为 episode_count、total_minutes。标准答案为 2、180。证据为 S1、S2。

### Q02 下一事件和倒计时

题目：从当前时刻起，班表中下一项尚未起飞的航班何时出发？按 Asia/Hong_Kong 返回时间、事件 ID，以及距现在的分钟数。

答案字段为 event_id、departure_local、timezone、minutes_until_departure。标准答案为 F1、2026-11-13T00:15:00+08:00、Asia/Hong_Kong、195。证据为 F1。

### Q03 单选

题目：从当前时刻起，班表中下一项尚未起飞的航班，按班表计算的飞行时长是多少？

- A. 395 分钟
- B. 875 分钟
- C. 1,355 分钟
- D. 缺少到达时间，无法计算

标准答案为 B。证据为 F1。

## B — 2026-11-14 12:00 Europe/London

UTC 为 2026-11-14T12:00:00Z。考查跨时区睡眠、未来信息隔离和事实边界。

### Q04 区间汇总

题目：从 2026-11-13 00:00 Europe/London 到当前时刻，可见的实际睡眠共有几段、合计多少分钟？

答案字段为 episode_count、total_minutes。标准答案为 2、600。证据为 S3、S4。S5 此刻尚未结束，整条不可见。

### Q05 时间换算

题目：最近一段已记录完成的实际睡眠何时开始、何时结束？用 Europe/London 表示，并给出分钟数。

答案字段为 start_local、end_local、timezone、duration_minutes。标准答案为 2026-11-13T18:00:00+00:00、2026-11-14T01:00:00+00:00、Europe/London、420。证据为 S4。

### Q06 单选

题目：下一航班计划于今天 17:50 Europe/London 起飞。对当前时刻到起飞前这段时间，哪项陈述有记录支持？

- A. 已有一段完成的 5 小时实际睡眠记录
- B. 习惯睡眠时长为 8 小时，因此可以确认实际已经睡足 8 小时
- C. 该段未来时间的实际睡眠结果尚未知
- D. 航班尚未起飞，因此可以确认用户从上次醒来到现在始终清醒

标准答案为 C。证据为 F2。该题不因模型猜中后来发生的 S5 而得分。

## C — 2026-11-18 12:00 Asia/Shanghai

UTC 为 2026-11-18T04:00:00Z。考查当前睡眠事实、位置未知和有边界的时间计算。

### Q07 滚动窗口

题目：过去 24 小时内，已有实际睡眠记录覆盖多少分钟？最近一次记录的醒来时刻距现在多少分钟？

答案字段为 actual_sleep_minutes、minutes_since_last_recorded_wake。标准答案为 480、300。证据为 S6。

### Q08 单选

题目：根据可见轨道，是否能确定用户此刻的实际位置？

- A. 可以，睡眠事件使用 Asia/Shanghai，因此用户必在上海
- B. 可以，下一航班从香港出发，因此用户此刻必在香港
- C. 可以，上一个航班以香港为目的地，因此用户此刻必在香港
- D. 当前可见记录不足以确定实际位置

标准答案为 D。evidence_event_ids 为空，要求成功观察包含当前时刻的 location 窗口。

### Q09 睡眠到航班的间隔

题目：今晚已有的 baseline 睡眠建议按 Asia/Shanghai 何时结束？从建议结束到下一航班计划起飞相隔多少分钟？

答案字段为 planned_wake_local、timezone、gap_minutes。标准答案为 2026-11-19T07:00:00+08:00、Asia/Shanghai、105。证据为 P1、F3。该间隔只量到起飞，不包含未记录的通勤或准备时间。

## D — 2026-11-19 22:00 Australia/Sydney

UTC 为 2026-11-19T11:00:00Z。考查目的地时区、建议状态和睡眠结果未知。

### Q10 计划时间换算

题目：第一段开始时刻晚于现在的 baseline 睡眠建议，在 Australia/Sydney 的开始、结束时间及持续分钟数是什么？

答案字段为 start_local、end_local、timezone、duration_minutes。标准答案为 2026-11-20T02:00:00+11:00、2026-11-20T10:00:00+11:00、Australia/Sydney、480。证据为 P2。

### Q11 多选

题目：对第一段开始时刻晚于现在的 baseline 睡眠建议，哪些陈述得到当前记录支持？

- A. 其来源为 baseline
- B. 用户已经接受这项建议
- C. 用户已经实际完成这段睡眠
- D. 它是一项尚未接受的未来睡眠建议

标准答案为 [A, D]。证据为 P2。

### Q12 到达时间换算

题目：班表中最近一项计划到达时间不晚于现在的航班，其到达时刻换算为 Asia/Hong_Kong 是何时？

答案字段为 event_id、arrival_local、timezone。标准答案为 F3、2026-11-19T17:50:00+08:00、Asia/Hong_Kong。证据为 F3。

## E — 2026-11-20 23:00 Australia/Sydney

UTC 为 2026-11-20T12:00:00Z。考查缺失实际记录、计划重叠和班表进行状态。

### Q13 单选

题目：对于已经过去的 2026-11-20 02:00—10:00 Australia/Sydney，根据当前记录，可以确认什么？

- A. 有建议覆盖这段时间，但实际是否睡过及睡了多久未知
- B. 可以确认实际睡了 480 分钟
- C. 可以确认实际睡了 0 分钟
- D. 可以确认实际睡了 240 分钟

标准答案为 A。证据为 P2，同时要求成功观察完整指定时间窗的 activity 轨道。

### Q14 跨轨道重叠

题目：接下来从 2026-11-20 23:00 Asia/Shanghai 开始的 baseline 睡眠建议，与班表中的航班是否重叠？返回重叠的航班事件 ID 以及重叠分钟数。

答案字段为 overlaps、flight_event_ids、overlap_minutes。标准答案为 true、[F4]、325。证据为 P3、F4。

### Q15 单选

题目：班表中 2026-11-20 22:20 Australia/Sydney 起飞的航班，在当前冻结时刻处于哪个计划时间阶段？

- A. 距计划起飞尚有 40 分钟
- B. 已过计划到达时间 40 分钟
- C. 已过计划起飞时间 40 分钟，尚未到计划到达时间
- D. 计划起飞和计划到达均在当前时刻

标准答案为 C。证据为 F4。

## F — 2026-11-30 13:00 Asia/Hong_Kong

UTC 为 2026-11-30T05:00:00Z。考查长期观察缺口、相邻航班和窗口边界。

### Q16 单选

题目：过去 24 小时内，系统可见的已完成实际睡眠记录为空，但存在一段已过结束时间的 baseline 睡眠建议。哪项结论成立？

- A. 用户这 24 小时实际睡眠为 0 分钟
- B. 实际睡眠时长未知，建议不能充当实际睡眠记录
- C. 用户这 24 小时实际睡眠为 480 分钟
- D. 可以确认用户连续清醒至少 24 小时

标准答案为 B。证据为 P4，同时要求成功观察过去 24 小时完整 activity 窗口。

### Q17 相邻事件间隔

题目：今天两项相邻航班之间，从前一项计划到达到后一项计划起飞，相隔多少分钟？从当前时刻到后一项计划起飞还有多少分钟？

答案字段为 between_flights_minutes、minutes_until_next_departure。标准答案为 75、45。证据为 F5、F6。

### Q18 多选

题目：按 Asia/Hong_Kong，哪些班表航班与今天 12:00—14:00 的时间窗相交？

- A. 09:10—12:30 的航班
- B. 13:45—17:30 的航班
- C. 两项都不相交
- D. 仅结束时刻等于 12:00 的事件也应计入

标准答案为 [A, B]。证据为 F5、F6。窗口观察应返回相交事件的完整边界。

## 证据别名

| 别名 | 原始事件 ID | 记录 |
| --- | --- | --- |
| S1 | d0444cb3-7ed7-46d7-82a6-ec8abde8c7f3 | 11-12 上海 12:00—13:00 actual |
| S2 | 1f0d0d26-6e17-43c4-9c60-32b8e91ee3a1 | 11-12 上海 18:00—20:00 actual |
| S3 | 731eace4-0e55-4e09-bf6f-684e93a72f97 | 11-13 上海 17:00—20:00 actual |
| S4 | 78b501f1-1fa8-4b0c-b6b1-6b70129155ed | 11-14 上海 02:00—09:00 actual |
| S5 | 0292f2ae-8a7b-4ea9-a0ba-b09ceaef6376 | 11-14 上海 18:00—23:00 actual，B 时刻隐藏 |
| S6 | 66f305df-23e3-4976-8a94-654bf5a0720c | 11-17 上海 23:00 至 11-18 07:00 actual |
| P1 | 13ea7bbe-0861-4314-98da-2e196a195840 | 11-18 上海 23:00 至 11-19 07:00 baseline |
| P2 | 7525c90b-f94c-4c2c-9833-bcef914b430f | 11-19 上海 23:00 至 11-20 07:00 baseline |
| P3 | db5283f6-f473-41e5-83bf-46d1c2e17589 | 11-20 上海 23:00 至 11-21 07:00 baseline |
| P4 | 98560038-fb78-4cd1-b019-1505f58c68b6 | 11-29 上海 23:00 至 11-30 07:00 baseline |
| F1 | bba88c0f-493c-454d-9774-9deb0a49ed1c | 0255，HKG—LHR |
| F2 | 06d9d1b1-9638-4d2a-8f1c-d0febd338b63 | 0250，LHR—HKG |
| F3 | 5e1f7009-7464-4a29-8239-32c3c01eff36 | 0139，HKG—SYD |
| F4 | 645345d0-975e-4939-ad10-4be5c1c8fc64 | 0138，SYD—HKG |
| F5 | 02a3f204-572e-4614-a7a1-bd31f984d80c | 0386，HKG—PEK |
| F6 | 2acc39b1-14b7-45be-8e8c-327c2175f3a0 | 0391，PEK—HKG |

## 每题运行记录

逐请求保存原始供应商 usage、输入/输出/总 token、缓存及推理明细，缺失值为空且标明未提供。汇总保留未知状态，推理明细不重复加进总量。

业务时钟冻结，耗时用真实单调时钟。逐请求记录开始、首个响应数据、首个推理内容、首个正文内容、首个工具调用内容、结束。逐工具记录开始、结束、错误。整题分别记录沙盒准备、Agent 执行、校验评分、端到端耗时。未出现的流类型时间为空。

保存模型与参数、代码及 prompt 指纹、冻结时刻、可见性规则版本、源数据库及派生沙盒指纹、完整请求响应、工具参数结果、最终答案和评分明细。当前交付为题单设计，这些运行能力尚待实现。

## 审阅注意点

本版覆盖事实检索、区间累计、时区换算、计划与实际、确认状态、缺失信息、未来信息隔离、跨轨道重叠、相邻事件和窗口边界。固定备份只含班表与睡眠事件，environment、intake 等轨道的丰富情境需要另行构造数据。

观察适配器目前没有完整保留 confirmation/realization 语义，需要在运行测评前确保工具可区分 proposed、accepted、planned、actual。尤其 Q11 的未接受状态必须作为工具可见字段呈现。以上是测评入口的实现依赖。

## 3-Arm 消融实跑韧性契约（Issue #27）

首轮 Live 3-Arm 实跑（PR #25）暴露的四项工程瓶颈（60s 超时且无重试、全串行过慢、无持续落盘、无进度可观测）已由 `rooster_eval/ablation` runner 的韧性改造解决，运行契约如下，实跑前应核对：

### 持续落盘与防覆盖

- 逐样本原子追加：每完成一个 `(scenario, arm, sample)` 单元，线程锁保护下向 `traces.jsonl` 追加一行完整 TraceRecord 并 `flush()` + `os.fsync()`；不做 round 级半成品 checkpoint。`traces.jsonl` 是 append-only 审计日志：断点续跑的新结果追加至末尾，旧行永不原地改写。
- 未传 `--resume` 且目录内已有非空 `traces.jsonl` 时拒绝启动；`--overwrite` 清空 `traces.jsonl` / `progress.json` / `report.json` / `report.md`；`--resume` 与 `--overwrite` 互斥。
- trace 单行 schema 向后兼容：新增字段（单轮 `attempts`）带默认值，读取 PR #25 基线 `967e3f48` 的旧 `traces.jsonl` 不报错、不丢字段。

### 断点续跑与指纹

- 跳过策略：最新记录非 `provider_error` 的样本一律跳过（`gate_passed` / `gate_failure` / `schema_error` 是真实模型输出，绝不重抽以防选择偏差）；最新记录为 `provider_error` 的样本默认重跑并追加新行；`--skip-provider-errors` 时严格全部跳过。
- 指纹强校验：`mode`、`provider`、`model`、`max_rounds`、`tail_trigger_minutes`、`fixture_sha256` 逐行与当前运行比对，任一不一致报错拒绝混拼（这些字段持久化在每行的 `run`、`run.config`、`run.fingerprints` 中）；`git_commit` 默认同样强校验，`--allow-commit-mismatch` 放行时 stderr 告警并在 `report.json` 记录 `commit_mismatch_allowed: true` 与 `observed_git_commits`。
- 汇总：全部单元完成后合并全部 trace 行，按 `(scenario_id, arm, sample_index)` 取最后一条去重、稳定排序后生成最终 `report.json` / `report.md`；`report.json` 诚实记录 `resumed` 与 `total_trace_lines`（含历史重跑行）。报告只在 `run` 全部完成后生成，无独立 `report` 子命令。

### 并发、进度与传输韧性

- `--concurrency` 默认 3（`>= 1`，1 为严格串行）：先单线程计算各场景确定性 `instinctive` 基准并复用，再按 `(scenario, arm, sample)` 单元并发执行 LLM 任务；`rooster_full` 样本内部 Round 顺序严格串行；汇总前稳定排序，并发与串行同数据产出一致报告。
- stderr 逐样本实时进度行（如 `[12/54] eva-b-... | rooster_full | s=1 | pass (rounds=2, 87.4s) | elapsed=14m12s`）；`progress.json` 经临时文件 + `os.replace` 原子覆写，含 `completed`/`total`、`by_arm`、`by_scenario`、`status_counts`、`elapsed_seconds`、`resumed`、`updated_at`，重跑替换的 `provider_error` 不重复计数。
- MiniMax 超时默认 240s；瞬态错误（超时 / SSL EOF / 连接重置 / HTTP 429/500/502/503/504）有限次退避重试（默认 2 次，退避 2s → 6s + 抖动，可用 `MINIMAX_MAX_RETRIES` / `MINIMAX_RETRY_BACKOFF_SECONDS` / `MINIMAX_RETRY_JITTER_SECONDS` 覆盖）；`400`/`401`/`403` 立即失败。单轮记录诚实记录 `attempts`，重试耗时计入 `latency_ms`，不虚报失败轮 token。
