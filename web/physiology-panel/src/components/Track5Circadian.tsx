/**
 * Track 5 — Circadian Phase Shift & Alignment (Issue #32).
 *
 * Continuous Layer 1 internal phase shift Δφ(t) (hours; classic jet-lag
 * sign: eastward < 0, westward > 0) as dual-arm curves over the shared
 * 15-min lattice, overlaid with the Layer 2 per-internal-day Composite
 * Phase Deviation (CPD) dots — each dot carries the day's x / y vector
 * components and CPD magnitude (hours) in a native <title> tooltip, so the
 * daily markers never collide with the continuous curve labels.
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

const PHI_MIN = -3.5
const PHI_MAX = 3
const PHI_TICKS = [-3, -2, -1, 0, 1, 2, 3]

const COLORS = {
  baseline: '#2E7D32',
  comparison: '#2563EB',
  cpd: '#DC2626',
}

interface Track5Props {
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

export function Track5Circadian({ panel, scenario, frame, tailOn, view, baselineView,
                                  realizedGrid, curves, onCurve, armFocus, t }: Track5Props) {
  const gridMeta = panel.grid
  const viewGrid = view ? panel.grids[view.grid_id] : null
  const baselineGrid = armFocus === 'both' && baselineView
    ? panel.grids[baselineView.grid_id] ?? null
    : null
  const scale = makeXScale(gridMeta.start_offset_hours,
    tailOn ? gridMeta.tail_end_offset_hours : gridMeta.horizon_end_offset_hours)
  const crosshair = useCrosshair()
  const referenceMs = Date.parse(scenario.reference_time_utc)

  const phiScale = makeYScale(PLOT_TOP, PLOT_H, PHI_MIN, PHI_MAX)
  const xFor = (i: number) => scale.x(offsetAt(gridMeta, i))
  const domainEnd = tailOn ? gridMeta.tail_end_offset_hours : gridMeta.horizon_end_offset_hours

  const renderPhi = (grid: PanelGrid, color: string, testId: string, strokeWidth: number,
                     opacity: number, dashed: boolean) => {
    const { startIdx, endIdx } = visibleIndexRange(grid, gridMeta, tailOn)
    // R1 Spec B1: raw Δφ values MUST be mapped through the band's Y scale
    // before they are valid SVG coordinates.
    const yFor = (i: number) => {
      const value = grid.delta_phi_h[i]
      return value === null || !Number.isFinite(value) ? null : phiScale.y(value)
    }
    const d = pathForIndices(startIdx, endIdx, xFor, yFor)
    return (
      <path data-testid={testId} d={d} fill="none" stroke={color} strokeWidth={strokeWidth}
        strokeDasharray={dashed ? '5 4' : undefined} opacity={opacity} />
    )
  }

  const phiDot = (grid: PanelGrid | null, color: string, testId: string) => {
    if (!grid || crosshair.index === null) {
      return null
    }
    const value = grid.delta_phi_h[crosshair.index]
    if (value === null || value === undefined) {
      return null
    }
    const { startIdx, endIdx } = visibleIndexRange(grid, gridMeta, tailOn)
    if (crosshair.index < startIdx || crosshair.index > endIdx) {
      return null
    }
    return (
      <CrosshairDot index={crosshair.index} xFor={xFor}
        yFor={(i) => {
          const v = grid.delta_phi_h[i]
          return v === null || v === undefined ? null : phiScale.y(v)
        }}
        color={color} testId={testId} value={value} />
    )
  }

  const legend = (
    <>
      <CurveChip color={view ? COLORS.comparison : COLORS.baseline} label={t('curveDphi')} on={curves.dphi}
        onToggle={() => onCurve('dphi')} testId="curve-toggle-dphi" />
      <CurveChip color={COLORS.cpd} label={t('curveCpd')} on={curves.cpd}
        onToggle={() => onCurve('cpd')} testId="curve-toggle-cpd" />
      {realizedGrid && <StaticLegendChip dashed label={t('legendRealized')} />}
      <StaticLegendChip color={COLORS.baseline} label={t('legendBaselineCurve')} />
    </>
  )

  return (
    <TrackSvg
      title={t('track5Title')}
      testId="track5"
      ariaLabel={t('track5Title')}
      panel={panel}
      scenario={scenario}
      frame={frame}
      tailOn={tailOn}
      viewGrid={viewGrid ?? baselineGrid}
      plotHeight={PLOT_HEIGHT}
      legend={legend}
      t={t}
    >
      <BandTitle top={12} text={t('band5')} />
      <BandFrame top={PLOT_TOP} height={PLOT_H} yMin={PHI_MIN} yMax={PHI_MAX}
        ticks={PHI_TICKS} format={(v) => v.toFixed(0)} />
      {/* zero phase-shift line: no travel / no light shift ⇒ Δφ ≡ 0 */}
      <line x1={LABEL_W} x2={LABEL_W + PLOT_W} y1={phiScale.y(0)} y2={phiScale.y(0)}
        stroke="#94A3B8" strokeDasharray="2 4" />
      <text x={LABEL_W + PLOT_W - 6} y={phiScale.y(0) - 4} fontSize={10} fill="#64748B"
        textAnchor="end" paintOrder="stroke" stroke="#FFFFFF" strokeWidth={3}>
        {t('zeroPhaseLine')}
      </text>

      {viewGrid && curves.dphi
        && renderPhi(viewGrid, COLORS.comparison, 'track5-dphi', 1.9, 1, false)}
      {baselineGrid && curves.dphi
        && renderPhi(baselineGrid, COLORS.baseline, 'track5-dphi-baseline', 1.7, 0.9, false)}
      {realizedGrid && curves.dphi
        && renderPhi(realizedGrid, COLORS.comparison, 'track5-dphi-realized', 1.4, 0.55, true)}

      {/* Layer 2 daily CPD markers of the selected plan (current view). */}
      {view && curves.cpd && view.cpd_daily.map((day, index) => {
        const startMs = Date.parse(day.start_utc)
        const endMs = Date.parse(day.end_utc)
        const midOffsetH = ((startMs + endMs) / 2 - referenceMs) / 3_600_000
        if (day.cpd === null || midOffsetH < gridMeta.start_offset_hours
          || midOffsetH > domainEnd) {
          return null
        }
        const cx = scale.x(midOffsetH)
        const cy = phiScale.y(day.cpd)
        return (
          <g key={`cpd-${index}`} data-testid={index === 0 ? 'track5-cpd-dot' : undefined}>
            <circle cx={cx} cy={cy} r={5} fill={COLORS.cpd} fillOpacity={0.85}
              stroke="#FFFFFF" strokeWidth={1.2}>
              <title>
                {`${t('cpdDay')} ${day.day} · x ${day.x === null ? '—' : day.x.toFixed(2)} h`
                  + ` · y ${day.y === null ? '—' : day.y.toFixed(2)} h`
                  + ` · CPD ${day.cpd.toFixed(2)} h`}
              </title>
            </circle>
            <text x={cx} y={cy - 9} fontSize={9} fontWeight={700} fill={COLORS.cpd}
              textAnchor="middle" paintOrder="stroke" stroke="#FFFFFF" strokeWidth={2.5}>
              {day.cpd.toFixed(2)}
            </text>
          </g>
        )
      })}

      {viewGrid && crosshair.index !== null && curves.dphi && (
        phiDot(viewGrid, COLORS.comparison, 'track5-dot-dphi')
      )}
      {baselineGrid && crosshair.index !== null && curves.dphi && (
        phiDot(baselineGrid, COLORS.baseline, 'track5-dot-dphi-baseline')
      )}
    </TrackSvg>
  )
}
