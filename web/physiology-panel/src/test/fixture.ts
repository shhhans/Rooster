/**
 * Deterministic synthetic rooster-panel-v1 fixture for Vitest. Structurally
 * complete (coarse 4 h grid instead of 15 min — the panel never assumes the
 * step size) with: 6 Eva scenarios, 2 arms × 3 samples, one gate-failing
 * sample (fallback effective + preserved raw plan), duties with airport-pair
 * labels, a fixed Commitment, actual sleep history, daytime + dual-gate
 * windows, and PASS/FAIL sample badges.
 */
import type { ArmMeta, PanelData, PanelGrid, PanelRun, PanelScenario, PanelView, PanelState } from '../types'

const STEP_HOURS = 4
const START = -48
const HORIZON_END = 120
const TAIL_END = 144
const POINT_COUNT = (TAIL_END - START) / STEP_HOURS + 1 // 49
const REFERENCE_INDEX = (0 - START) / STEP_HOURS // 12
const HORIZON_END_INDEX = (HORIZON_END - START) / STEP_HOURS // 42

export const FAILING_SAMPLE = 1

function seq(offset: number, length: number): number[] {
  return Array.from({ length }, (_, index) =>
    Math.round((offset + index * STEP_HOURS) * 100) / 100)
}

function makeState(): PanelState[] {
  return Array.from({ length: POINT_COUNT }, (_, index) => {
    const offset = START + index * STEP_HOURS
    if (offset % 24 === -16 || offset % 24 === -12) {
      return 'sleep'
    }
    if (offset === 4 || offset === 8) {
      return 'duty'
    }
    return 'awake_off_duty'
  })
}

function makeGrid(gridId: number, withDualGate = true,
                  variant: 'base' | 'realized' = 'base'): PanelGrid {
  const state = makeState()
  const dualGate = withDualGate
    ? [{
        start_utc: '2026-11-12T17:00:00Z',
        end_utc: '2026-11-12T21:00:00Z',
        start_offset_hours: 4,
        end_offset_hours: 8,
      }]
    : []
  // Realized Sensitivity variant: deliberately distinct trajectories so the
  // dashed overlay (Track 2–5) is distinguishable from the planned curves.
  const realized = variant === 'realized'
  return {
    grid_id: gridId,
    point_count: POINT_COUNT,
    covers_tail: true,
    state,
    p_ms: Array.from({ length: POINT_COUNT }, (_, i) =>
      realized ? 240 + (i % 6) * 10 : 250 + (i % 12) * 12),
    s_ms: Array.from({ length: POINT_COUNT }, (_, i) =>
      realized ? 180 + (i % 5) * 8 : 170 + (i % 7) * 5),
    t_ms: Array.from({ length: POINT_COUNT }, () => (realized ? 295 : 300)),
    d: Array.from({ length: POINT_COUNT }, () => (realized ? 0.29 : 0.31)),
    delta_phi_h: Array.from({ length: POINT_COUNT }, () => (realized ? -0.1 : -0.2)),
    sol_min: Array.from({ length: POINT_COUNT }, (_, i) =>
      realized ? 8 + (i % 3) : 12 + (i % 5)),
    spontaneous_duration_h: Array.from({ length: POINT_COUNT }, (_, i) =>
      realized ? 7.4 + (i % 3) * 0.1 : 6.5 + (i % 4) * 0.2),
    d_bar: Array.from({ length: POINT_COUNT }, (_, i) =>
      realized ? 0.01 : Math.round((0.02 * Math.sin(i / 5)) * 1e4) / 1e4),
    reserve_score: Array.from({ length: POINT_COUNT }, () => (realized ? 97.4 : 94.2)),
    local_offset_minutes: Array.from({ length: POINT_COUNT }, () => 480),
    dual_gate_windows: dualGate,
  }
}

function kpis(gatePassed: boolean, wEff: number) {
  return {
    w_eff: wEff,
    d_bar_end: -0.0044,
    d_instant_end: 0.0458,
    reserve_score_end: 100.0,
    exceedance_340ms_h: gatePassed ? 2.5 : 4.167,
    supra_auc_ms_hours: 132.92,
    pvt_mean_ms: 278.53,
    pvt_p95_ms: 366.16,
    pvt_max_ms: 387.19,
    mean_reciprocal_rt_per_s: 3.66,
    off_duty_awake_h: 55.5,
    flexible_commitment_overlap_h: 0,
    habit_deviation_h: 32.6,
    local_daytime_coverage_h: 49.7,
    local_daytime_coverage_fraction: 0.62,
    cpd_mean_h: 0.779,
    cpd_max_h: 1.56,
    total_sleep_h: gatePassed ? 32.0 : 37.2,
    block_count: gatePassed ? 4 : 5,
    gate_passed: gatePassed,
  }
}

function makeView(kind: 'raw' | 'effective', gridId: number, passed: boolean,
                  wEff: number, comparison: PanelView['comparison'],
                  realizedGridId: number | null = gridId): PanelView {
  const blocks = [
    { id: `${kind}-b0`, start_utc: '2026-11-12T21:00:00Z', end_utc: '2026-11-13T09:00:00Z',
      start_offset_hours: 8, end_offset_hours: 20, planned_hours: 12.0 as number | null },
    { id: `${kind}-b1`, start_utc: '2026-11-13T21:00:00Z', end_utc: '2026-11-14T05:00:00Z',
      start_offset_hours: 32, end_offset_hours: 40, planned_hours: 8.0 as number | null },
    // Null planned hours / null diagnostics: exercises the honest '—' hover
    // rendering (R4 blocking fix) — never '0.0 h planned' or 'SE 0%'.
    { id: `${kind}-b2`, start_utc: '2026-11-14T09:00:00Z', end_utc: '2026-11-14T15:00:00Z',
      start_offset_hours: 44, end_offset_hours: 50, planned_hours: null as number | null },
  ]
  return {
    kind,
    blocks,
    validity_gate: {
      passed,
      criteria: { hard_constraints: passed, sol_hard_gate: passed },
      failure_reasons: passed ? [] : [
        { code: 'duty_overlap', block_id: blocks[0].id, detail: 'overlaps duty span' },
        { code: 'sleep_efficiency_below_85', block_id: blocks[1].id, detail: 'SE 78.0% < 85%' },
      ],
    },
    sleep_blocks: blocks.map((block, blockIndex) => ({
      block_id: block.id,
      start_utc: block.start_utc,
      end_utc: block.end_utc,
      start_offset_hours: block.start_offset_hours,
      end_offset_hours: block.end_offset_hours,
      track: 'main_sleep' as const,
      planned_hours: block.planned_hours,
      sol_minutes: blockIndex === 2 ? null : 11.7,
      sol_optimal: true,
      spontaneous_duration_h: 7.99,
      realized_sleep_h: block.planned_hours === null ? null : block.planned_hours - 0.2,
      sleep_efficiency: blockIndex === 2 ? null : (passed ? 0.97 : 0.78),
      unfilled_plan_h: 0,
      truncation_deficit_h: 0,
      cliff_margin_h: 1.2,
      inertia_buffer_ok: true,
      passed,
      failure_reasons: passed ? [] : [{ code: 'duty_overlap', block_id: block.id, detail: 'x' }],
    })),
    kpis: kpis(passed, wEff),
    cpd_daily: [
      { day: 0, start_utc: '2026-11-12T13:00:00Z', end_utc: '2026-11-13T13:00:00Z',
        x: -1.1, y: 0, cpd: 1.56 },
      { day: 1, start_utc: '2026-11-13T13:00:00Z', end_utc: '2026-11-14T13:00:00Z',
        x: -0.9, y: 0.2, cpd: 0.92 },
    ],
    grid_id: gridId,
    // A gate-failing raw plan has no Realized Sensitivity view (ADR-0004:
    // realized is defined for effective plans only) — honest null.
    realized: realizedGridId === null ? null : {
      blocks: [
        { block_id: blocks[0].id, planned_hours: 10.0, sol_minutes: 11.7,
          spontaneous_duration_h: 7.99, realized_sleep_h: 9.6, unachieved_h: 0.4,
          realized_start_utc: '2026-11-12T21:12:00Z', realized_end_utc: '2026-11-13T06:48:00Z' },
      ],
      kpis: {
        w_eff: wEff - 1.2,
        d_bar_end: 0.01,
        reserve_score_end: 97.4,
        exceedance_340ms_h: 3.1,
        pvt_mean_ms: 281.2,
        pvt_p95_ms: 370.1,
        off_duty_awake_h: 56.1,
        cpd_mean_h: 0.8,
      },
      grid_id: realizedGridId,
    },
    kpi_144h: { ...kpis(passed, wEff), d_bar_end: -0.0101, reserve_score_end: 100.0 },
    comparison,
  }
}

function makeRun(sampleIndex: number, gridIds: { inst: number, pass: number, fail: number,
  instRealized: number, passRealized: number }, baselineBlocks: PanelRun['effective']): PanelRun {
  const isBaseline = sampleIndex >= 0 && gridIds.inst >= 0 && false // arms handled outside
  void isBaseline
  return {
    sample_index: sampleIndex,
    native_valid: sampleIndex !== FAILING_SAMPLE,
    failure_kind: sampleIndex === FAILING_SAMPLE ? 'gate_failure' : null,
    failure_reasons: sampleIndex === FAILING_SAMPLE
      ? ['duty_overlap', 'sleep_efficiency_below_85'] : [],
    used_fallback: sampleIndex === FAILING_SAMPLE,
    effective_source: sampleIndex === FAILING_SAMPLE ? 'baseline_fallback' : 'raw',
    is_baseline: false,
    raw: sampleIndex === FAILING_SAMPLE
      ? makeView('raw', gridIds.fail, false, 32.2, null, null)
      : makeView('raw', gridIds.pass, true, 36.8, null, gridIds.passRealized),
    effective: sampleIndex === FAILING_SAMPLE
      ? baselineBlocks
      : makeView('effective', gridIds.pass, true, 36.8,
          { delta_w_eff: 1.28, delta_d_bar_end: 0.01, delta_reserve_score_end: -2.1,
            delta_exceedance_340ms_h: 0.4, delta_pvt_p95_ms: 3.9 }, gridIds.passRealized),
  }
}

function makeScenario(letter: string, ids: number[]): PanelScenario {
  // Planned views share ids[0] (structurally complete synthetic grid); the
  // failing raw plan renders its own distinct grid ids[2] so Raw/Effective
  // grid switching is observable; realized views point at the distinct
  // realized-variant grids ids[3]/ids[4].
  const instGrid = ids[0]
  const passGrid = ids[0]
  const failGrid = ids[2]
  const instRealized = ids[3]
  const passRealized = ids[4]
  const baselineEffective: PanelView = {
    ...makeView('effective', instGrid, true, 35.5, null, instRealized),
    kind: 'effective',
  }
  const runs: Record<string, PanelRun[]> = {
    instinctive: [0, 1, 2].map((sample) => ({
      sample_index: sample,
      native_valid: true,
      failure_kind: null,
      failure_reasons: [],
      used_fallback: false,
      effective_source: 'raw',
      is_baseline: true,
      raw: { ...baselineEffective, kind: 'raw' as const },
      effective: baselineEffective,
    })),
    vanilla_llm: [0, 1, 2].map((sample) => makeRun(sample, {
      inst: instGrid, pass: passGrid, fail: failGrid,
      instRealized, passRealized,
    }, baselineEffective)),
  }
  return {
    scenario_id: `eva-${letter.toLowerCase()}-fixture`,
    name: `Eva ${letter}`,
    label: `Eva ${letter} · HKG–LHR`,
    frozen_moment: letter,
    route_family: 'HKG-LHR',
    insight: {
      en: `Synthetic scenario ${letter} for panel tests.`,
      zh: `面板测试用合成场景 ${letter}。`,
    },
    reference_time_utc: '2026-11-12T13:00:00Z',
    horizon_hours: 120.0,
    home_timezone: 'Asia/Shanghai',
    habits: { bed_local_hour: 23, wake_local_hour: 7, sleep_need_hours: 8 },
    duties: [
      { id: `duty-${letter}-1`, kind: 'flight', flight_id: '0255', label: 'HKG → LHR',
        origin: 'HKG', destination: 'LHR', origin_timezone: 'Asia/Hong_Kong',
        destination_timezone: 'Europe/London',
        start_utc: '2026-11-12T16:15:00Z', end_utc: '2026-11-13T06:50:00Z',
        start_offset_hours: 3.25, end_offset_hours: 17.83, window: 'planning' },
      { id: `duty-${letter}-2`, kind: 'flight', flight_id: '0250', label: 'LHR → HKG',
        origin: 'LHR', destination: 'HKG', origin_timezone: 'Europe/London',
        destination_timezone: 'Asia/Hong_Kong',
        start_utc: '2026-11-14T17:50:00Z', end_utc: '2026-11-15T06:35:00Z',
        start_offset_hours: 52.83, end_offset_hours: 65.58, window: 'planning' },
    ],
    commitments: [
      { id: `commit-${letter}`, label: 'Airport commute', locked: true,
        start_utc: '2026-11-13T08:00:00Z', end_utc: '2026-11-13T09:00:00Z',
        start_offset_hours: 19, end_offset_hours: 20 },
    ],
    actual_sleep_history: [
      { id: `hist-${letter}`, role: 'main',
        start_utc: '2026-11-11T15:00:00Z', end_utc: '2026-11-11T23:00:00Z',
        start_offset_hours: -46, end_offset_hours: -38 },
      { id: `hist2-${letter}`, role: 'main',
        start_utc: '2026-11-12T04:00:00Z', end_utc: '2026-11-12T12:00:00Z',
        start_offset_hours: -33, end_offset_hours: -25 },
    ],
    local_daytime_windows: [
      { start_utc: '2026-11-10T23:00:00Z', end_utc: '2026-11-11T07:00:00Z',
        start_offset_hours: -38, end_offset_hours: -30 },
      { start_utc: '2026-11-11T23:00:00Z', end_utc: '2026-11-12T07:00:00Z',
        start_offset_hours: -14, end_offset_hours: -6 },
    ],
    tail_window: { start_utc: '2026-11-17T13:00:00Z', end_utc: '2026-11-18T13:00:00Z',
      hours: 24, duty_count: 0 },
    runs,
  }
}

export function makeFixture(): PanelData {
  let nextId = 0
  const nextGrid = () => {
    const id = nextId
    nextId += 1
    return id
  }
  const letters = ['A', 'B', 'C', 'D', 'E', 'F']
  const grids: PanelGrid[] = []
  const scenarios = letters.map((letter) => {
    const ids = [nextGrid(), nextGrid(), nextGrid(), nextGrid(), nextGrid()]
    grids.push(makeGrid(ids[0], ids[0] % 2 === 0))
    grids.push(makeGrid(ids[1], ids[1] % 2 === 0))
    grids.push(makeGrid(ids[2], ids[2] % 2 === 0))
    grids.push(makeGrid(ids[3], false, 'realized'))
    grids.push(makeGrid(ids[4], false, 'realized'))
    return makeScenario(letter, ids)
  })
  const arms: Record<string, ArmMeta> = {
    instinctive: { label: 'Instinctive Sleeper', role: 'baseline' },
    vanilla_llm: { label: 'Vanilla LLM', role: 'comparison' },
  }
  return {
    schema_version: 'rooster-panel-v1',
    source: {
      kind: 'ablation-traces',
      trace_schema_version: 'rooster-eval-trace-v1',
      harness_version: 'rooster-eval-ablation-v1',
      mode: 'live',
      provider: 'fixture',
      model: 'fixture-model',
      arms: ['instinctive', 'vanilla_llm'],
      samples_per_arm: 3,
      unit_count: 36,
      snapshot_time_utc: '2026-12-21T13:42:29Z',
    },
    grid: {
      step_minutes: STEP_HOURS * 60,
      start_offset_hours: START,
      horizon_end_offset_hours: HORIZON_END,
      tail_end_offset_hours: TAIL_END,
      offset_hours: seq(START, POINT_COUNT),
      reference_index: REFERENCE_INDEX,
      horizon_end_index: HORIZON_END_INDEX,
      point_count_full: POINT_COUNT,
      point_count_core: POINT_COUNT,
    },
    arms,
    grids,
    scenarios,
  }
}
