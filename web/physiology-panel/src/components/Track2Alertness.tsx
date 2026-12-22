/**
 * Track 2 — Layer 1 UMP Alertness & Homeostasis (Issue #32).
 *
 * Band 1: continuous P(t) (PVT mean RT, ms) with the ADR-0001 visual/data
 * boundary enforced visually — P(t) inside Duty spans is reference-only
 * (dashed, muted), non-duty waking is solid, sleep spans are faint, and the
 * rose ">340 ms (0.06% BAC)" exceedance shading is rendered ONLY over
 * non-duty waking runs that cross the 340 ms coral dashed threshold line.
 * Band 2: homeostatic sleep pressure S(t) and spontaneous-wake threshold
 * T(t) on one shared ms scale, each with its own visibility toggle.
 */
import type { PanelData, PanelGrid, PanelScenario, PanelState, PanelView,
  TimezoneFrame, CurveKey, CurveVisibility } from '../types'
import type { TFunc } from '../i18n'
import {
  makeXScale, makeYScale, offsetAt, padEndRuns, pathForIndices,
  runsWhere, visibleIndexRange,
} from '../trackLayout'
import { BandFrame, BandTitle, CrosshairDot, ThresholdLine, TrackSvg } from './TrackSvg'
import { CurveChip, StaticLegendChip } from './CurveChip'
import { useCrosshair } from '../CrosshairContext'

const P_MAX = 600
const P_TICKS = [0, 150, 300, 450, 600]
const ST_MIN = 100
const ST_MAX = 520
const ST_TICKS = [100, 200, 300, 400, 500]
const PLOT_TOP_P = 20
const PLOT_H_P = 150
const PLOT_TOP_ST = 188
const PLOT_H_ST = 110
const PLOT_HEIGHT = PLOT_TOP_ST + PLOT_H_ST // 298

const COLORS = {
  baseline: '#2E7D32',
  comparison: '#2563EB',
  exceed: '#FB7185',
}

interface Track2Props {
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

export function Track2Alertness({ panel, scenario, frame, tailOn, view, baselineView,
                                  realizedGrid, curves, onCurve, armFocus, t }: Track2Props) {
  const gridMeta = panel.grid
  const viewGrid = view ? panel.grids[view.grid_id] : null
  const baselineGrid = armFocus === 'both' && baselineView
    ? panel.grids[baselineView.grid_id] ?? null
    : null
  const scale = makeXScale(gridMeta.start_offset_hours,
    tailOn ? gridMeta.tail_end_offset_hours : gridMeta.horizon_end_offset_hours)
  const crosshair = useCrosshair()

  const pScale = makeYScale(PLOT_TOP_P, PLOT_H_P, 0, P_MAX)
  const stScale = makeYScale(PLOT_TOP_ST, PLOT_H_ST, ST_MIN, ST_MAX)

  const xFor = (i: number) => scale.x(offsetAt(gridMeta, i))
  const referenceGrid = viewGrid ?? baselineGrid
  const { startIdx, endIdx } = referenceGrid
    ? visibleIndexRange(referenceGrid, gridMeta, tailOn)
    : { startIdx: 0, endIdx: -1 }

  /**
   * ADR-0001 P(t) rendering for one arm grid: solid on `awake_off_duty`,
   * dashed+muted on `duty` (reference-only), faint on `sleep`. Runs are
   * end-padded by one lattice step so adjacent styles share the boundary
   * edge with zero gap.
   */
  const renderP = (grid: PanelGrid, color: string, suffix: string, opacity: number) => {
    const { startIdx, endIdx } = visibleIndexRange(grid, gridMeta, tailOn)
    const byState = (state: PanelState) => (i: number) => grid.state[i] === state
    // R1 Spec B1: raw P(t) values MUST be mapped through the P band's
    // Y scale before they are valid SVG coordinates.
    const yFor = (i: number) => {
      const value = grid.p_ms[i]
      return value === null || !Number.isFinite(value) ? null : pScale.y(value)
    }
    const style = (state: PanelState, extra: Record<string, string | number | undefined>,
                   testId: string) =>
      padEndRuns(runsWhere(byState(state), startIdx, endIdx), startIdx, endIdx)
        .map(([a, b]) => pathForIndices(a, b, xFor, yFor))
        .filter(Boolean)
        .map((d, index) => (
          <path key={index} d={d} fill="none" stroke={color}
            data-testid={index === 0 ? testId : undefined} {...extra} />
        ))
    return (
      <g data-testid={`track2-p-${suffix}`} opacity={opacity}>
        {style('awake_off_duty', { strokeWidth: 1.8 }, `track2-p-solid-${suffix}`)}
        {style('duty', { strokeWidth: 1.4, strokeDasharray: '5 4', opacity: 0.55 },
          `track2-p-duty-${suffix}`)}
        {style('sleep', { strokeWidth: 1.1, opacity: 0.3 }, `track2-p-sleep-${suffix}`)}
      </g>
    )
  }

  const renderLine = (grid: PanelGrid, series: 's_ms' | 't_ms',
                      color: string, testId: string, dashed: boolean, opacity: number) => {
    const { startIdx, endIdx } = visibleIndexRange(grid, gridMeta, tailOn)
    const yFor = (i: number) => {
      const value = grid[series][i]
      return value === null || !Number.isFinite(value) ? null : stScale.y(value)
    }
    const d = pathForIndices(startIdx, endIdx, xFor, yFor)
    return (
      <path data-testid={testId} d={d} fill="none" stroke={color} strokeWidth={1.6}
        strokeDasharray={dashed ? '5 4' : undefined} opacity={opacity} />
    )
  }

  // Rose exceedance shading: ONLY non-duty waking runs of the current view
  // grid whose P(t) crosses the 340 ms threshold (ADR-0004 hard boundary),
  // clipped to the planning horizon (offset_hours >= 0, ADR-0004 §5) so the
  // shading matches the KPI `>340 ms exceedance` accounting exactly.
  const exceedRuns = referenceGrid
    ? runsWhere((i) => i >= gridMeta.reference_index
        && referenceGrid.state[i] === 'awake_off_duty'
        && referenceGrid.p_ms[i] !== null && (referenceGrid.p_ms[i] as number) > 340,
        startIdx, endIdx)
    : []

  const dot = (grid: PanelGrid | null, series: 'p_ms' | 's_ms' | 't_ms',
               yScale: typeof pScale, color: string, testId: string) => {
    if (!grid || crosshair.index === null || crosshair.index < startIdx
      || crosshair.index > endIdx) {
      return null
    }
    return (
      <CrosshairDot
        index={crosshair.index}
        xFor={xFor}
        yFor={(i) => (grid[series][i] === null
          ? null
          : yScale.y(grid[series][i] as number))}
        color={color}
        testId={testId}
        value={grid[series][crosshair.index] ?? 0}
      />
    )
  }

  const legend = (
    <>
      <CurveChip color={view ? COLORS.comparison : COLORS.baseline} label={t('curveP')} on={curves.p}
        onToggle={() => onCurve('p')} testId="curve-toggle-p" />
      <CurveChip color={view ? COLORS.comparison : COLORS.baseline} label={t('curveS')} on={curves.s}
        onToggle={() => onCurve('s')} testId="curve-toggle-s" />
      <CurveChip color={view ? COLORS.comparison : COLORS.baseline} label={t('curveT')} on={curves.t}
        onToggle={() => onCurve('t')} testId="curve-toggle-t" dashed />
      {realizedGrid && <StaticLegendChip dashed label={t('legendRealized')} />}
      <StaticLegendChip dashed color={view ? COLORS.comparison : COLORS.baseline}
        label={t('legendDutyDashed')} />
      <StaticLegendChip color={COLORS.exceed} label={t('legendExceed')} />
      <StaticLegendChip color={COLORS.baseline}
        label={t('legendBaselineCurve')} />
    </>
  )

  return (
    <TrackSvg
      title={t('track2Title')}
      testId="track2"
      ariaLabel={t('track2Title')}
      panel={panel}
      scenario={scenario}
      frame={frame}
      tailOn={tailOn}
      viewGrid={referenceGrid}
      plotHeight={PLOT_HEIGHT}
      dutyBand={{ top: PLOT_TOP_P, height: PLOT_H_P }}
      legend={legend}
      t={t}
    >
      <BandTitle top={12} text={t('band2P')} />
      <BandFrame top={PLOT_TOP_P} height={PLOT_H_P} yMin={0} yMax={P_MAX}
        ticks={P_TICKS} />
      {exceedRuns.map(([a, b], index) => (
        <rect key={index} data-testid={index === 0 ? 'track2-exceedance' : undefined}
          x={scale.x(offsetAt(gridMeta, a))}
          width={(offsetAt(gridMeta, b) - offsetAt(gridMeta, a)) * scale.pxPerHour}
          y={PLOT_TOP_P} height={PLOT_H_P} fill={COLORS.exceed} opacity={0.22} />
      ))}
      <ThresholdLine yScale={pScale} value={340} color="#DC2626"
        label={t('threshold340')} />
      {viewGrid && curves.p && renderP(viewGrid, COLORS.comparison, 'comparison', 1)}
      {baselineGrid && curves.p && renderP(baselineGrid, COLORS.baseline, 'baseline', 0.9)}
      {realizedGrid && curves.p
        && renderP(realizedGrid, COLORS.comparison, 'realized', 0.55)}
      {viewGrid && crosshair.index !== null && curves.p && (
        dot(viewGrid, 'p_ms', pScale, COLORS.comparison, 'track2-dot-p')
      )}
      {baselineGrid && crosshair.index !== null && curves.p && (
        dot(baselineGrid, 'p_ms', pScale, COLORS.baseline, 'track2-dot-p-baseline')
      )}

      <BandTitle top={PLOT_TOP_ST - 8} text={t('band2ST')} />
      <BandFrame top={PLOT_TOP_ST} height={PLOT_H_ST} yMin={ST_MIN} yMax={ST_MAX}
        ticks={ST_TICKS} />
      {viewGrid && curves.s
        && renderLine(viewGrid, 's_ms', COLORS.comparison, 'track2-s', false, 1)}
      {viewGrid && curves.t
        && renderLine(viewGrid, 't_ms', COLORS.comparison, 'track2-t', true, 0.9)}
      {baselineGrid && curves.s
        && renderLine(baselineGrid, 's_ms', COLORS.baseline,
          'track2-s-baseline', false, 0.9)}
      {baselineGrid && curves.t
        && renderLine(baselineGrid, 't_ms', COLORS.baseline,
          'track2-t-baseline', true, 0.8)}
      {realizedGrid && curves.s
        && renderLine(realizedGrid, 's_ms', COLORS.comparison,
          'track2-s-realized', true, 0.55)}
      {realizedGrid && curves.t
        && renderLine(realizedGrid, 't_ms', COLORS.comparison,
          'track2-t-realized', true, 0.55)}
      {viewGrid && crosshair.index !== null && curves.s && (
        dot(viewGrid, 's_ms', stScale, COLORS.comparison, 'track2-dot-s')
      )}
      {viewGrid && crosshair.index !== null && curves.t && (
        dot(viewGrid, 't_ms', stScale, COLORS.comparison, 'track2-dot-t')
      )}
    </TrackSvg>
  )
}
