/**
 * Bottom synchronized readout bar (Issue #32): sticky, monospace,
 * tabular-nums strip driven by the shared crosshair lattice index.
 *
 * Shows the crosshair instant in the active Home / Local / UTC frame, the
 * duty / sleep / awake state of the selected plan, and the key physiology
 * readouts of BOTH arms (Instinctive Sleeper baseline vs comparison arm):
 * P(t), S(t), T(t), Eq 2 SOL, Eq 3 spontaneous duration, ReserveScore,
 * d̄(t), d(t) and Δφ(t).
 */
import type { PanelData, PanelGrid, PanelScenario, PanelView, TimezoneFrame } from '../types'
import type { TFunc } from '../i18n'
import { useCrosshair } from '../CrosshairContext'
import { formatReadoutStamp } from '../format'
import { gridStepHours, offsetAt, visibleIndexRange } from '../trackLayout'

interface MetricDef {
  key: string
  label: string
  unit: string
  digits: number
}

const METRICS: MetricDef[] = [
  { key: 'p', label: 'P', unit: 'ms', digits: 1 },
  { key: 's', label: 'S', unit: 'ms', digits: 1 },
  { key: 't', label: 'T', unit: 'ms', digits: 1 },
  { key: 'sol', label: 'SOL', unit: 'min', digits: 1 },
  { key: 'eq3', label: 'Eq3', unit: 'h', digits: 2 },
  { key: 'rs', label: 'RS', unit: '', digits: 1 },
  { key: 'dbar', label: 'd̄', unit: '', digits: 4 },
  { key: 'd', label: 'd', unit: '', digits: 3 },
  { key: 'dphi', label: 'Δφ', unit: 'h', digits: 2 },
]

function metricValue(grid: PanelGrid | null, key: string, index: number): string {
  if (!grid || index < 0 || index >= grid.point_count) {
    return '—'
  }
  const lookup: Record<string, (number | null)[] | undefined> = {
    p: grid.p_ms,
    s: grid.s_ms,
    t: grid.t_ms,
    sol: grid.sol_min,
    eq3: grid.spontaneous_duration_h,
    rs: grid.reserve_score,
    dbar: grid.d_bar,
    d: grid.d,
    dphi: grid.delta_phi_h,
  }
  const value = lookup[key]?.[index]
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return '—'
  }
  return value.toFixed(METRICS.find((metric) => metric.key === key)?.digits ?? 1)
}

export function ReadoutBar({ panel, scenario, baselineView, view, frame, tailOn,
                              baselineArmLabel, comparisonArmLabel, hasComparisonArm = true, t }: {
  panel: PanelData
  scenario: PanelScenario
  baselineView: PanelView | null
  view: PanelView | null
  frame: TimezoneFrame
  tailOn: boolean
  baselineArmLabel: string
  comparisonArmLabel: string
  hasComparisonArm?: boolean
  t: TFunc
}) {
  const crosshair = useCrosshair()
  const gridMeta = panel.grid
  const viewGrid = view ? panel.grids[view.grid_id] : null
  const baselineGrid = baselineView ? panel.grids[baselineView.grid_id] ?? null : null
  const index = crosshair.index

  // Clamp to the visible lattice so a stale index from a longer domain
  // (e.g. after turning the tail off) can never read past the grid. The
  // timestamp, state chip and EVERY metric cell derive from this single
  // clamped index (R1 Standards S1: no mixed pre/post-clamp values).
  const referenceGrid = viewGrid ?? baselineGrid
  const visible = referenceGrid
    ? visibleIndexRange(referenceGrid, gridMeta, tailOn)
    : { startIdx: 0, endIdx: -1 }
  const clamped = index === null ? null
    : Math.min(Math.max(index, visible.startIdx), visible.endIdx)

  const stamp = clamped !== null
    ? formatReadoutStamp(
        scenario, frame, offsetAt(gridMeta, clamped), Date.parse(scenario.reference_time_utc),
        referenceGrid?.local_offset_minutes ?? null, gridMeta.start_offset_hours,
        gridStepHours(gridMeta))
    : null
  const state = clamped !== null && referenceGrid && clamped < referenceGrid.point_count
    ? referenceGrid.state[clamped]
    : null
  const stateLabel = state === 'duty'
    ? t('stateDuty')
    : state === 'sleep'
      ? t('stateSleep')
      : state === 'awake_off_duty'
        ? t('stateAwake')
        : '—'
  const stateClass = state === 'duty'
    ? 'readout-state-chip state-duty'
    : state === 'sleep'
      ? 'readout-state-chip state-sleep'
      : 'readout-state-chip state-awake'

  return (
    <section className="readout card" data-testid="readout-bar" aria-live="polite">
      <div className="readout-cell readout-time" data-testid="readout-time">
        <span className="readout-k">{t('readoutTime')}</span>
        <span className="readout-v">{stamp ?? '—'}</span>
        {crosshair.locked && <span className="readout-lock">{t('readoutLocked')}</span>}
      </div>
      <div className="readout-cell" data-testid="readout-state-cell">
        <span className="readout-k">{t('readoutState')}</span>
        <span className={stateClass} data-testid="readout-state">{stateLabel}</span>
      </div>
      <div className="readout-arm readout-arm-baseline" data-testid="readout-baseline">
        <span className="readout-arm-name readout-arm-baseline-name">
          {baselineArmLabel}
        </span>
        {METRICS.map((metric) => (
          <span key={metric.key} className="readout-metric" data-testid={`readout-${metric.key}-baseline`}>
            <span className="readout-k">{metric.label}</span>
            <span className="readout-v">{metricValue(baselineGrid, metric.key, clamped ?? -1)}</span>
            {metric.unit && <span className="readout-u">{metric.unit}</span>}
          </span>
        ))}
      </div>
      {hasComparisonArm && <div className="readout-arm readout-arm-comparison" data-testid="readout-comparison">
        <span className="readout-arm-name readout-arm-comparison-name">
          {view ? comparisonArmLabel : '—'}
        </span>
        {METRICS.map((metric) => (
          <span key={metric.key} className="readout-metric" data-testid={`readout-${metric.key}-comparison`}>
            <span className="readout-k">{metric.label}</span>
            <span className="readout-v">{metricValue(viewGrid, metric.key, clamped ?? -1)}</span>
            {metric.unit && <span className="readout-u">{metric.unit}</span>}
          </span>
        ))}
      </div>}
      {clamped === null && (
        <span className="readout-hint" data-testid="readout-hint">{t('readoutHint')}</span>
      )}
    </section>
  )
}
