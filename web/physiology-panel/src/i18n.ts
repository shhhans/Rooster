/**
 * UI strings. Default English is aligned with GLOSSARY.md canonical terms
 * (Instinctive Sleeper, Off-Duty Waking Quality, ReserveScore, Sleep Block,
 * Validity, Duty, Commitment, Composite Phase Deviation, Realized
 * Sensitivity, Reference Time); the Chinese toggle keeps canonical model
 * proper nouns (Instinctive Sleeper, ReserveScore) untranslated.
 */
import type { Lang } from './types'

const EN: Record<string, string | ((...args: any[]) => string)> = {
  panelTitle: 'Rooster Physiology & Schedule Panel',
  panelSubtitle: 'Read-only rooster-panel-v1 snapshot · zero backend',
  snapshotMeta: (mode: string, model: string, units: number, time: string) =>
    `${mode} · ${model} · ${units} runs · snapshot ${time}`,
  languageToggle: 'EN / 中文',
  scenarioPickerLabel: 'Eva scenario',
  controlBarLabel: 'View controls',
  armLabel: 'Comparison arm',
  viewModeLabel: 'Plan view',
  raw: 'Raw',
  effective: 'Effective',
  effectiveFallbackHint: 'Effective = Instinctive Sleeper fallback',
  timezoneLabel: 'Timezone',
  tzHome: 'Home',
  tzLocal: 'Local',
  tzUTC: 'UTC',
  tailLabel: '144 h Tail',
  tailOn: 'Tail +24 h on',
  tailOff: 'Tail off',
  sampleLabel: 'Samples',
  sample: (index: number) => `Sample ${index}`,
  pass: 'PASS',
  fail: 'FAIL',
  baselineCardTitle: 'Instinctive Sleeper',
  comparisonCardTitle: 'Comparison arm',
  deltaCardTitle: 'compare_sleep_plans deltas',
  versus: 'vs',
  kpiSleepBlocks: 'Sleep Blocks / Total Sleep',
  kpiWeff: 'W_eff (Off-Duty Waking Quality)',
  kpiReserve: 'End ReserveScore (d_bar)',
  kpiPvt: 'PVT Mean / P95 / Max',
  kpiExceed: '>340 ms exceedance',
  kpiOffDutyAwake: 'Off-Duty Awake',
  kpiCpd: 'Composite Phase Deviation (daily mean)',
  kpiValidity: 'Validity',
  fallbackBadge: 'Fallback',
  h: 'h',
  ms: 'ms',
  blocks: 'blocks',
  track1Title: 'Track 1 — Schedule & Sleep Swimlanes',
  laneDuty: 'Duty',
  laneCommitments: 'Commitments',
  laneActualSleep: 'Actual Sleep (history)',
  laneBaseline: 'Instinctive Sleeper (baseline)',
  laneComparison: 'Comparison arm',
  legendDaytime: 'Local daytime window',
  legendDualGate: 'Dual-gate eligible (SOL ≤ 30 min & Eq 3 > 6 h)',
  legendHistory: 'History zone (t0 − 48 h → t0)',
  legendTail: 'Recovery Tail (+120 h → +144 h)',
  legendReference: 'Reference Time t0',
  legendDuty: 'Duty (hard constraint)',
  legendCommitment: 'Commitment',
  legendSleepBaseline: 'Baseline Sleep Block',
  legendSleepComparison: 'Comparison Sleep Block',
  legendSleepFail: 'Failing Sleep Block (Raw)',
  insightTitle: 'Scenario insight',
  noRawPlan: 'Raw plan not evaluable (structurally invalid); showing Effective.',
  loading: 'Loading panel data…',
  loadError: 'Failed to load panel data.',
  daylightLabel: 'Day',
  efficiency: 'SE',
} as const

export type StringKey = keyof typeof EN

const ZH: Record<string, string | ((...args: any[]) => string)> = {
  panelTitle: 'Rooster 生理与排程面板',
  panelSubtitle: '只读 rooster-panel-v1 快照 · 零后端',
  snapshotMeta: (mode: string, model: string, units: number, time: string) =>
    `${mode} · ${model} · ${units} 个样本 · 快照 ${time}`,
  languageToggle: 'EN / 中文',
  scenarioPickerLabel: 'Eva 场景',
  controlBarLabel: '视图控制',
  armLabel: '对照臂',
  viewModeLabel: '方案视图',
  raw: 'Raw（原始）',
  effective: 'Effective（生效）',
  effectiveFallbackHint: 'Effective = 回退至 Instinctive Sleeper',
  timezoneLabel: '时区',
  tzHome: 'Home',
  tzLocal: 'Local',
  tzUTC: 'UTC',
  tailLabel: '144 h 尾段',
  tailOn: '尾段 +24 h 开',
  tailOff: '尾段关',
  sampleLabel: '样本',
  sample: (index: number) => `样本 ${index}`,
  pass: 'PASS',
  fail: 'FAIL',
  baselineCardTitle: 'Instinctive Sleeper（基线臂）',
  comparisonCardTitle: '对照臂',
  deltaCardTitle: 'compare_sleep_plans 差值',
  versus: '对比',
  kpiSleepBlocks: '睡眠块 / 总睡眠',
  kpiWeff: 'W_eff（非值勤清醒质量）',
  kpiReserve: '末端 ReserveScore（d_bar）',
  kpiPvt: 'PVT 均值 / P95 / 峰值',
  kpiExceed: '>340 ms 超阈时长',
  kpiOffDutyAwake: '非值勤清醒时长',
  kpiCpd: 'Composite Phase Deviation（日均）',
  kpiValidity: '有效性 Validity',
  fallbackBadge: '回退',
  h: 'h',
  ms: 'ms',
  blocks: '块',
  track1Title: '轨 1 — 排程与睡眠泳道',
  laneDuty: '值勤 Duty',
  laneCommitments: '个人安排 Commitment',
  laneActualSleep: '实际睡眠（历史）',
  laneBaseline: 'Instinctive Sleeper（基线臂）',
  laneComparison: '对照臂',
  legendDaytime: '本地白昼活动窗',
  legendDualGate: '双门准入区（SOL ≤ 30 min 且 Eq 3 > 6 h）',
  legendHistory: '历史区（t0 − 48 h → t0）',
  legendTail: '恢复尾段（+120 h → +144 h）',
  legendReference: 'Reference Time（参考时刻 t0）',
  legendDuty: '值勤 Duty（硬约束）',
  legendCommitment: 'Commitment',
  legendSleepBaseline: '基线臂睡眠块',
  legendSleepComparison: '对照臂睡眠块',
  legendSleepFail: '失败睡眠块（Raw）',
  insightTitle: '场景洞察',
  noRawPlan: 'Raw 方案结构非法、不可评估；当前展示 Effective。',
  loading: '面板数据加载中…',
  loadError: '面板数据加载失败。',
  daylightLabel: '天',
  efficiency: 'SE',
}

export function makeT(lang: Lang) {
  return (key: StringKey, ...args: unknown[]): string => {
    const entry = (lang === 'zh' ? ZH[key] : EN[key]) as string |
      ((...rest: any[]) => string) | undefined
    if (typeof entry === 'function') {
      return entry(...args)
    }
    return entry ?? String(key)
  }
}

export type TFunc = ReturnType<typeof makeT>
