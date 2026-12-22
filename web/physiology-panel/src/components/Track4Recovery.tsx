/**
 * Track 4 — Layer 2 Slow-Debt Recovery & Instantaneous Debt (Issue #32).
 *
 * Causal 24 h Slow-Debt Recovery Curve overlaying the Layer 1 instantaneous
 * sleep debt: ReserveScore 0–100 on the left axis (solid), d̄(t) (dashed)
 * and d(t) (solid, thin) on a shared right "sleep-debt units" axis with a
 * marked zero line. The zero-jump Reference Time t0 line, history zone and
 * optional 120 h → 144 h Recovery Tail zone are shared with all tracks.
 */
import type { CurveKey, CurveVisibility, PanelData, PanelGrid, PanelScenario,
  PanelView, TimezoneFrame } from '../types'
import type { TFunc } from '../i18n'
import {
  LABEL_W, PLOT_W, makeXScale, makeYScale, offsetAt, pathForIndices,
  visibleIndexRange,
} from '../trackLayout'
import { BandFrame, BandTitle, CrosshairDot, TrackSvg } from './TrackSvg'
import { CurveChip, StaticLegendChip } from './CurveChip'
import { useCrosshair } from '../CrosshairContext'

const PLOT_TOP = 20
const PLOT_H = 210
const PLOT_HEIGHT = PLOT_TOP + PLOT_H // 230

const RESERVE_MIN = 0
const RESERVE_MAX = 100
const RESERVE_TICKS = [0, 25, 50, 75, 100]
const DEBT_MIN = -0.1
const DEBT_MAX = 0.8
const DEBT_TICKS = [0, 0.2, 0.4, 0.6, 0.8]

const COLORS = {
  baseline: '#2E7D32',
  comparison: '#2563EB',
  zero: '#94A3B8',
}

interface Track4Props {
  panel: PanelData
  scenario: PanelScenario
  frame: TimezoneFrame
  tailOn: boolean
  view: PanelView | null
  baselineView: PanelView | null
  realizedGrid: PanelGrid | null
  curves: CurveVisibility
  onCurve: (key: CurveKey) => void
  armFocus: 'both' | 'focus'
  t: TFunc
}

export function Track4Recovery({ panel, scenario, frame, tailOn, view, baselineView,
                                 realizedGrid, curves, onCurve, armFocus, t }: Track4Props) {
  const gridMeta = panel.grid
  const viewGrid = view ? panel.grids[view.grid_id] : null
  const baselineGrid = armFocus === 'both' && baselineView
    ? panel.grids[baselineView.grid_id] ?? null
    : null
  const scale = makeXScale(gridMeta.start_offset_hours,
    tailOn ? gridMeta.tail_end_offset_hours : gridMeta.horizon_end_offset_hours)
  const crosshair = useCrosshair()

  const reserveScale = makeYScale(PLOT_TOP, PLOT_H, RESERVE_MIN, RESERVE_MAX)
  const debtScale = makeYScale(PLOT_TOP, PLOT_H, DEBT_MIN, DEBT_MAX)

  const xFor = (i: number) => scale.x(offsetAt(gridMeta, i))

  const renderSeries = (grid: PanelGrid, key: 'reserve_score' | 'd_bar' | 'd',
                        yScale: typeof reserveScale, color: string, testId: string,
                        dashed: boolean, strokeWidth: number, opacity: number) => {
    const { startIdx, endIdx } = visibleIndexRange(grid, gridMeta, tailOn)
    // R1 Spec B1: raw ReserveScore / d̄ / d values MUST be mapped through
    // their axis scale before they are valid SVG coordinates.
    const yFor = (i: number) => {
      const value = grid[key][i]
      return value === null || value === undefined || !Number.isFinite(value)
        ? null
        : yScale.y(value)
    }
    const d = pathForIndices(startIdx, endIdx, xFor, yFor)
    return (
      <path data-testid={testId} d={d} fill="none" stroke={color}
        strokeWidth={strokeWidth} strokeDasharray={dashed ? '5 4' : undefined}
        opacity={opacity} />
    )
  }

  const dot = (grid: PanelGrid | null, key: 'reserve_score' | 'd_bar' | 'd',
               yScale: typeof reserveScale, color: string, testId: string) => {
    if (!grid || crosshair.index === null) {
      return null
    }
    const value = grid[key][crosshair.index]
    if (value === null || value === undefined) {
      return null
    }
    return (
      <CrosshairDot index={crosshair.index} xFor={xFor}
        yFor={(i) => {
          const v = grid[key][i]
          return v === null || v === undefined ? null : yScale.y(v)
        }}
        color={color} testId={testId} value={value} />
    )
  }

  const legend = (
    <>
      <CurveChip color={view ? COLORS.comparison : COLORS.baseline} label={t('curveReserve')} on={curves.reserve}
        onToggle={() => onCurve('reserve')} testId="curve-toggle-reserve" />
      <CurveChip color={view ? COLORS.comparison : COLORS.baseline} label={t('curveDbar')} on={curves.dbar}
        onToggle={() => onCurve('dbar')} testId="curve-toggle-dbar" dashed />
      <CurveChip color={view ? COLORS.comparison : COLORS.baseline} label={t('curveD')} on={curves.d}
        onToggle={() => onCurve('d')} testId="curve-toggle-d" />
      {realizedGrid && <StaticLegendChip dashed label={t('legendRealized')} />}
      <StaticLegendChip color={COLORS.baseline} label={t('legendBaselineCurve')} />
    </>
  )

  return (
    <TrackSvg
      title={t('track4Title')}
      testId="track4"
      ariaLabel={t('track4Title')}
      panel={panel}
      scenario={scenario}
      frame={frame}
      tailOn={tailOn}
      viewGrid={viewGrid ?? baselineGrid}
      plotHeight={PLOT_HEIGHT}
      legend={legend}
      t={t}
    >
      <BandTitle top={12} text={t('band4')} />
      <BandFrame top={PLOT_TOP} height={PLOT_H} yMin={RESERVE_MIN} yMax={RESERVE_MAX}
        ticks={RESERVE_TICKS} />
      {/* right "sleep-debt units" tick labels, halo-pinned inside the right
          edge so the shared viewBox width (and cross-track X alignment) is
          never broken */}
      {DEBT_TICKS.filter((tick) => tick > 0).map((tick) => (
        <text key={`debt-${tick}`} x={LABEL_W + PLOT_W - 4}
          y={debtScale.y(tick) + 3.5} fontSize={10} fill="#64748B"
          textAnchor="end" paintOrder="stroke" stroke="#FFFFFF" strokeWidth={3}>
          {tick.toFixed(1)}
        </text>
      ))}
      <line x1={LABEL_W} x2={LABEL_W + PLOT_W} y1={debtScale.y(0)} y2={debtScale.y(0)}
        stroke={COLORS.zero} strokeDasharray="2 4" />
      <text x={LABEL_W + PLOT_W - 6} y={debtScale.y(0) - 4} fontSize={10} fill={COLORS.zero}
        textAnchor="end" paintOrder="stroke" stroke="#FFFFFF" strokeWidth={3}>
        {t('zeroDebtLine')}
      </text>

      {viewGrid && curves.reserve
        && renderSeries(viewGrid, 'reserve_score', reserveScale, COLORS.comparison,
          'track4-reserve', false, 1.9, 1)}
      {viewGrid && curves.dbar
        && renderSeries(viewGrid, 'd_bar', debtScale, COLORS.comparison,
          'track4-dbar', true, 1.6, 0.95)}
      {viewGrid && curves.d
        && renderSeries(viewGrid, 'd', debtScale, COLORS.comparison,
          'track4-d', false, 1.2, 0.75)}
      {baselineGrid && curves.reserve
        && renderSeries(baselineGrid, 'reserve_score', reserveScale, COLORS.baseline,
          'track4-reserve-baseline', false, 1.7, 0.9)}
      {baselineGrid && curves.dbar
        && renderSeries(baselineGrid, 'd_bar', debtScale, COLORS.baseline,
          'track4-dbar-baseline', true, 1.4, 0.85)}
      {baselineGrid && curves.d
        && renderSeries(baselineGrid, 'd', debtScale, COLORS.baseline,
          'track4-d-baseline', false, 1.1, 0.65)}
      {realizedGrid && curves.reserve
        && renderSeries(realizedGrid, 'reserve_score', reserveScale, COLORS.comparison,
          'track4-reserve-realized', true, 1.4, 0.55)}
      {realizedGrid && curves.dbar
        && renderSeries(realizedGrid, 'd_bar', debtScale, COLORS.comparison,
          'track4-dbar-realized', true, 1.3, 0.5)}
      {realizedGrid && curves.d
        && renderSeries(realizedGrid, 'd', debtScale, COLORS.comparison,
          'track4-d-realized', true, 1.1, 0.45)}

      {viewGrid && crosshair.index !== null && curves.reserve && (
        dot(viewGrid, 'reserve_score', reserveScale, COLORS.comparison, 'track4-dot-reserve')
      )}
      {viewGrid && crosshair.index !== null && curves.dbar && (
        dot(viewGrid, 'd_bar', debtScale, COLORS.comparison, 'track4-dot-dbar')
      )}
      {viewGrid && crosshair.index !== null && curves.d && (
        dot(viewGrid, 'd', debtScale, COLORS.comparison, 'track4-dot-d')
      )}
      {baselineGrid && crosshair.index !== null && curves.reserve && (
        dot(baselineGrid, 'reserve_score', reserveScale, COLORS.baseline,
          'track4-dot-reserve-baseline')
      )}
    </TrackSvg>
  )
}
