/**
 * rooster-panel-v1 View-Model types (ADR-0004).
 *
 * The panel is a pure consumer: every number comes from the exported
 * snapshot; the panel computes no physiology. Fields are additive-only by
 * convention, so later slices extend these types without reshaping them.
 */

export type PanelState = 'awake_off_duty' | 'duty' | 'sleep'

export type TimezoneFrame = 'home' | 'local' | 'utc'

export type Lang = 'en' | 'zh'

export interface PanelSourceMeta {
  kind: string
  trace_schema_version?: string | null
  harness_version?: string | null
  mode?: string | null
  provider?: string | null
  model?: string | null
  arms: string[]
  samples_per_arm: number
  unit_count: number
  snapshot_time_utc?: string | null
}

export interface PanelGridMeta {
  step_minutes: number
  start_offset_hours: number
  horizon_end_offset_hours: number
  tail_end_offset_hours: number
  offset_hours: number[]
  reference_index: number
  horizon_end_index: number
  point_count_full: number
  point_count_core: number
}

export interface ArmMeta {
  label: string
  role: 'baseline' | 'comparison'
}

export interface GridWindow {
  start_utc: string
  end_utc: string
  start_offset_hours: number
  end_offset_hours: number
}

export interface PanelGrid {
  grid_id: number
  point_count: number
  covers_tail: boolean
  state: PanelState[]
  p_ms: (number | null)[]
  s_ms: (number | null)[]
  t_ms: (number | null)[]
  d: (number | null)[]
  delta_phi_h: (number | null)[]
  sol_min: (number | null)[]
  spontaneous_duration_h: (number | null)[]
  d_bar: (number | null)[]
  reserve_score: (number | null)[]
  local_offset_minutes: number[]
  dual_gate_windows: GridWindow[]
}

export interface DutyEvent {
  id: string
  kind: string
  flight_id?: string | null
  label: string
  origin?: string | null
  destination?: string | null
  origin_timezone?: string | null
  destination_timezone?: string | null
  start_utc: string
  end_utc: string
  start_offset_hours: number
  end_offset_hours: number
  window: 'planning' | 'tail'
}

export interface CommitmentEvent {
  id: string
  label: string
  locked: boolean
  start_utc: string
  end_utc: string
  start_offset_hours: number
  end_offset_hours: number
}

export interface SleepSpan {
  id: string
  role?: string | null
  source?: string | null
  start_utc: string
  end_utc: string
  start_offset_hours: number
  end_offset_hours: number
}

export interface GateFailure {
  code: string
  block_id?: string | null
  detail?: string | null
}

export interface SleepBlockDiagnostics {
  block_id: string
  start_utc: string
  end_utc: string
  start_offset_hours: number
  end_offset_hours: number
  track: 'main_sleep' | 'strategic_nap'
  planned_hours: number | null
  sol_minutes: number | null
  sol_optimal: boolean
  spontaneous_duration_h: number | null
  realized_sleep_h: number | null
  sleep_efficiency: number | null
  unfilled_plan_h: number | null
  truncation_deficit_h: number | null
  cliff_margin_h: number | null
  inertia_buffer_ok: boolean
  passed: boolean
  failure_reasons: GateFailure[]
}

export interface BlockSpan {
  id: string
  start_utc: string
  end_utc: string
  start_offset_hours: number
  end_offset_hours: number
  planned_hours: number | null
}

export interface PanelKpis {
  w_eff: number | null
  d_bar_end: number | null
  d_instant_end: number | null
  reserve_score_end: number | null
  exceedance_340ms_h: number | null
  supra_auc_ms_hours: number | null
  pvt_mean_ms: number | null
  pvt_p95_ms: number | null
  pvt_max_ms: number | null
  mean_reciprocal_rt_per_s?: number | null
  off_duty_awake_h: number | null
  flexible_commitment_overlap_h?: number | null
  habit_deviation_h?: number | null
  local_daytime_coverage_h?: number | null
  local_daytime_coverage_fraction?: number | null
  cpd_mean_h: number | null
  cpd_max_h?: number | null
  total_sleep_h: number | null
  block_count: number
  gate_passed: boolean
}

export interface CpDay {
  day: number
  start_utc: string
  end_utc: string
  x: number | null
  y: number | null
  cpd: number | null
}

export interface PanelComparison {
  delta_w_eff: number | null
  delta_d_bar_end: number | null
  delta_d_instant_end?: number | null
  delta_reserve_score_end: number | null
  delta_exceedance_340ms_h: number | null
  delta_pvt_mean_ms?: number | null
  delta_pvt_p95_ms: number | null
  delta_pvt_max_ms?: number | null
  delta_off_duty_awake_h?: number | null
  delta_cpd_mean_h?: number | null
  delta_total_sleep_h?: number | null
  delta_block_count?: number | null
  common_awake_delta_rt_ms?: number | null
  waking_quality_deltas?: Record<string, number | null>
}

export interface RealizedBlock {
  block_id: string
  planned_hours: number | null
  sol_minutes: number | null
  spontaneous_duration_h: number | null
  realized_sleep_h: number | null
  unachieved_h: number | null
  realized_start_utc?: string | null
  realized_end_utc?: string | null
}

export interface RealizedKpis {
  w_eff: number | null
  d_bar_end: number | null
  reserve_score_end: number | null
  exceedance_340ms_h: number | null
  pvt_mean_ms: number | null
  pvt_p95_ms?: number | null
  off_duty_awake_h?: number | null
  cpd_mean_h?: number | null
}

export interface RealizedView {
  blocks: RealizedBlock[]
  kpis: RealizedKpis
  grid_id: number
}

export interface PanelView {
  kind: 'raw' | 'effective'
  blocks: BlockSpan[]
  validity_gate: {
    passed: boolean
    criteria: Record<string, boolean>
    failure_reasons: GateFailure[]
  }
  sleep_blocks: SleepBlockDiagnostics[]
  kpis: PanelKpis
  cpd_daily: CpDay[]
  grid_id: number
  realized: RealizedView | null
  kpi_144h: PanelKpis | null
  comparison: PanelComparison | null
}

export interface PanelRun {
  sample_index: number
  native_valid: boolean
  failure_kind: string | null
  failure_reasons: string[]
  used_fallback: boolean
  effective_source: 'raw' | 'baseline_fallback'
  is_baseline: boolean
  raw: PanelView | null
  effective: PanelView | null
}

export interface ScenarioHabits {
  bed_local_hour?: number | string | null
  wake_local_hour?: number | string | null
  sleep_need_hours?: number | null
}

export interface PanelScenario {
  scenario_id: string
  name: string
  label: string
  frozen_moment?: string | null
  route_family?: string | null
  insight: { en: string; zh: string }
  reference_time_utc: string
  horizon_hours: number
  home_timezone: string
  habits: ScenarioHabits
  duties: DutyEvent[]
  commitments: CommitmentEvent[]
  actual_sleep_history: SleepSpan[]
  local_daytime_windows: GridWindow[]
  tail_window: { start_utc: string; end_utc: string; hours: number; duty_count: number }
  runs: Record<string, PanelRun[]>
}

export interface PanelData {
  schema_version: string
  source: PanelSourceMeta
  grid: PanelGridMeta
  arms: Record<string, ArmMeta>
  grids: PanelGrid[]
  scenarios: PanelScenario[]
}

/** Resolve the grid document of a view (views reference grids by id). */
export function gridOf(data: PanelData, view: PanelView): PanelGrid {
  return data.grids[view.grid_id]
}

/** Track visibility keys for the five synchronized tracks (Issue #32). */
export type TrackKey = 1 | 2 | 3 | 4 | 5

/** Per-curve visibility keys across Tracks 2–5. */
export type CurveKey = 'p' | 's' | 't' | 'sol' | 'spont' | 'reserve' | 'dbar' | 'd'
  | 'dphi' | 'cpd'

export interface CurveVisibility {
  p: boolean
  s: boolean
  t: boolean
  sol: boolean
  spont: boolean
  reserve: boolean
  dbar: boolean
  d: boolean
  dphi: boolean
  cpd: boolean
}

export const ALL_CURVES_ON: CurveVisibility = {
  p: true, s: true, t: true, sol: true, spont: true,
  reserve: true, dbar: true, d: true, dphi: true, cpd: true,
}

/** Dual-arm rendering: overlay baseline + comparison, or focus one arm. */
export type ArmFocus = 'both' | 'focus'
