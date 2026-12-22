/**
 * Track 3 — Layer 1 Feasibility Sweep (Issue #32).
 *
 * Two tightly stacked sub-plots sharing the identical 15-min X scale —
 * this avoids min/h dual-axis label collisions entirely:
 *   band 1: continuous Eq 2 predicted sleep-onset latency SOL(t) (min)
 *           with the 15 min optimal (green) and 30 min hard-gate (coral)
 *           dashed reference lines;
 *   band 2: continuous Eq 3 spontaneous sleep duration (h) with the 6.0 h
 *           long-sleep bifurcation (indigo) dashed reference line.
 * Y maxima adapt to the visible data (rounded to 15 min / 3 h steps) so the
 * exported real Eva sweeps (SOL up to 140 min) stay fully readable.
 */
import type { PanelData, PanelGrid, PanelScenario, PanelView, TimezoneFrame,
  CurveKey, CurveVisibility } from '../types'
import type { TFunc } from '../i18n'
import {
  makeXScale, makeYScale, niceCeil, offsetAt, pathForIndices,
  seriesMax, visibleIndexRange,
} from '../trackLayout'
import { BandFrame, BandTitle, CrosshairDot, ThresholdLine, TrackSvg } from './TrackSvg'
import { CurveChip, StaticLegendChip } from './CurveChip'
import { useCrosshair } from '../CrosshairContext'

const PLOT_TOP_SOL = 20
const PLOT_H_SOL = 130
const PLOT_TOP_SPONT = 188
const PLOT_H_SPONT = 110
const PLOT_HEIGHT = PLOT_TOP_SPONT + PLOT_H_SPONT // 298

const COLORS = {
  baseline: '#2E7D32',
  comparison: '#2563EB',
  optimal: '#2E7D32',
  hardGate: '#DC2626',
  bifurcation: '#6366F1',
}

interface Track3Props {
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

export function Track3Feasibility({ panel, scenario, frame, tailOn, view, baselineView,
                                    realizedGrid, curves, onCurve, armFocus, t }: Track3Props) {
  const gridMeta = panel.grid
  const viewGrid = view ? panel.grids[view.grid_id] : null
  const baselineGrid = armFocus === 'both' && baselineView
    ? panel.grids[baselineView.grid_id] ?? null
    : null
  const scale = makeXScale(gridMeta.start_offset_hours,
    tailOn ? gridMeta.tail_end_offset_hours : gridMeta.horizon_end_offset_hours)
  const crosshair = useCrosshair()

  const referenceGrid = viewGrid ?? baselineGrid
  const range = referenceGrid
    ? visibleIndexRange(referenceGrid, gridMeta, tailOn)
    : { startIdx: 0, endIdx: -1 }

  // Adaptive Y maxima over every rendered grid (never clip real curves).
  const grids = [viewGrid, baselineGrid, realizedGrid].filter(Boolean) as PanelGrid[]
  const solMax = Math.max(...grids.map((grid) =>
    seriesMax(grid.sol_min, range.startIdx, range.endIdx)), 45)
  const spontMax = Math.max(...grids.map((grid) =>
    seriesMax(grid.spontaneous_duration_h, range.startIdx, range.endIdx)), 9)
  const solTop = niceCeil(solMax * 1.04, 15)
  const spontTop = niceCeil(spontMax * 1.04, 3)
  const solScale = makeYScale(PLOT_TOP_SOL, PLOT_H_SOL, 0, solTop)
  const spontScale = makeYScale(PLOT_TOP_SPONT, PLOT_H_SPONT, 0, spontTop)
  const solTicks: number[] = []
  for (let tick = 0; tick <= solTop; tick += 15) {
    solTicks.push(tick)
  }
  const spontTicks: number[] = []
  for (let tick = 0; tick <= spontTop; tick += 3) {
    spontTicks.push(Math.round(tick * 10) / 10)
  }

  const xFor = (i: number) => scale.x(offsetAt(gridMeta, i))

  const renderSeries = (grid: PanelGrid, key: 'sol_min' | 'spontaneous_duration_h',
                        yScale: typeof solScale, color: string, testId: string,
                        strokeWidth: number, opacity: number) => {
    const { startIdx, endIdx } = visibleIndexRange(grid, gridMeta, tailOn)
    // R1 Spec B1: raw Eq 2 / Eq 3 values MUST be mapped through the band's
    // Y scale before they are valid SVG coordinates.
    const yFor = (i: number) => {
      const value = grid[key][i]
      return value === null || !Number.isFinite(value) ? null : yScale.y(value)
    }
    const d = pathForIndices(startIdx, endIdx, xFor, yFor)
    return (
      <path data-testid={testId} d={d} fill="none" stroke={color}
        strokeWidth={strokeWidth} opacity={opacity} />
    )
  }

  const dot = (grid: PanelGrid | null, key: 'sol_min' | 'spontaneous_duration_h',
               yScale: typeof solScale, color: string, testId: string) => {
    if (!grid || crosshair.index === null || crosshair.index < range.startIdx
      || crosshair.index > range.endIdx) {
      return null
    }
    const value = grid[key][crosshair.index]
    if (value === null) {
      return null
    }
    return (
      <CrosshairDot index={crosshair.index} xFor={xFor}
        yFor={(i) => (grid[key][i] === null ? null : yScale.y(grid[key][i] as number))}
        color={color} testId={testId} value={value} />
    )
  }

  const legend = (
    <>
      <CurveChip color={view ? COLORS.comparison : COLORS.baseline} label={t('curveSol')} on={curves.sol}
        onToggle={() => onCurve('sol')} testId="curve-toggle-sol" />
      <CurveChip color={view ? COLORS.comparison : COLORS.baseline} label={t('curveSpont')} on={curves.spont}
        onToggle={() => onCurve('spont')} testId="curve-toggle-spont" />
      {realizedGrid && <StaticLegendChip dashed label={t('legendRealized')} />}
      <StaticLegendChip dashed color={COLORS.optimal} label={t('threshold15')} />
      <StaticLegendChip dashed color={COLORS.hardGate} label={t('threshold30')} />
      <StaticLegendChip dashed color={COLORS.bifurcation} label={t('threshold6')} />
      <StaticLegendChip color={COLORS.baseline} label={t('legendBaselineCurve')} />
    </>
  )

  return (
    <TrackSvg
      title={t('track3Title')}
      testId="track3"
      ariaLabel={t('track3Title')}
      panel={panel}
      scenario={scenario}
      frame={frame}
      tailOn={tailOn}
      viewGrid={referenceGrid}
      plotHeight={PLOT_HEIGHT}
      legend={legend}
      t={t}
    >
      <BandTitle top={12} text={t('band3SOL')} />
      <BandFrame top={PLOT_TOP_SOL} height={PLOT_H_SOL} yMin={0} yMax={solTop}
        ticks={solTicks} format={(v) => `${v}m`} />
      <ThresholdLine yScale={solScale} value={15} color={COLORS.optimal}
        label={t('threshold15')} />
      <ThresholdLine yScale={solScale} value={30} color={COLORS.hardGate}
        label={t('threshold30')} />
      {viewGrid && curves.sol
        && renderSeries(viewGrid, 'sol_min', solScale, COLORS.comparison,
          'track3-sol', 1.8, 1)}
      {baselineGrid && curves.sol
        && renderSeries(baselineGrid, 'sol_min', solScale, COLORS.baseline,
          'track3-sol-baseline', 1.6, 0.9)}
      {realizedGrid && curves.sol
        && renderSeries(realizedGrid, 'sol_min', solScale, COLORS.comparison,
          'track3-sol-realized', 1.3, 0.55)}
      {viewGrid && crosshair.index !== null && curves.sol && (
        dot(viewGrid, 'sol_min', solScale, COLORS.comparison, 'track3-dot-sol')
      )}
      {baselineGrid && crosshair.index !== null && curves.sol && (
        dot(baselineGrid, 'sol_min', solScale, COLORS.baseline, 'track3-dot-sol-baseline')
      )}

      <BandTitle top={PLOT_TOP_SPONT - 8} text={t('band3Spont')} />
      <BandFrame top={PLOT_TOP_SPONT} height={PLOT_H_SPONT} yMin={0} yMax={spontTop}
        ticks={spontTicks} format={(v) => `${v}h`} />
      <ThresholdLine yScale={spontScale} value={6} color={COLORS.bifurcation}
        label={t('threshold6')} />
      {viewGrid && curves.spont
        && renderSeries(viewGrid, 'spontaneous_duration_h', spontScale,
          COLORS.comparison, 'track3-spont', 1.8, 1)}
      {baselineGrid && curves.spont
        && renderSeries(baselineGrid, 'spontaneous_duration_h', spontScale,
          COLORS.baseline, 'track3-spont-baseline', 1.6, 0.9)}
      {realizedGrid && curves.spont
        && renderSeries(realizedGrid, 'spontaneous_duration_h', spontScale,
          COLORS.comparison, 'track3-spont-realized', 1.3, 0.55)}
      {viewGrid && crosshair.index !== null && curves.spont && (
        dot(viewGrid, 'spontaneous_duration_h', spontScale, COLORS.comparison,
          'track3-dot-spont')
      )}
      {baselineGrid && crosshair.index !== null && curves.spont && (
        dot(baselineGrid, 'spontaneous_duration_h', spontScale, COLORS.baseline,
          'track3-dot-spont-baseline')
      )}
    </TrackSvg>
  )
}
