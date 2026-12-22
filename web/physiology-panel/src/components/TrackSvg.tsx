/**
 * Shared SVG scaffolding for Tracks 2–5 (Issue #32).
 *
 * Guarantees for every curve track:
 *  - identical viewBox width / left gutter / plot width as Track 1, so the
 *    15-min lattice maps to identical on-screen X positions (pixel-level
 *    cross-track alignment);
 *  - identical zone shading, Reference Time line, time axis and crosshair
 *    layers, drawn in a fixed paint order (zones → reference → curves →
 *    axis → crosshair);
 *  - one synchronized crosshair: pointer move snaps to the exact 15-min
 *    lattice point, click/Enter locks, Escape unlocks, arrows step by one
 *    grid point (keyboard accessible).
 */
import { useRef } from 'react'
import type { KeyboardEvent as ReactKeyboardEvent, MouseEvent as ReactMouseEvent, ReactNode,
  RefObject } from 'react'
import type { PanelData, PanelGrid, PanelGridMeta, PanelScenario, TimezoneFrame } from '../types'
import type { TFunc } from '../i18n'
import { useCrosshair } from '../CrosshairContext'
import {
  LABEL_W, PLOT_W, TRACK_WIDTH, indexForOffset, makeXScale,
  offsetAt, visibleIndexRange, type XScale,
} from '../trackLayout'
import { TimeAxisTicks } from './TimeAxis'
import { TrackZones, type DutyBand } from './TrackZones'

/**
 * Shared crosshair wiring for any track SVG: converts pointer X into the
 * exact 15-min lattice index (viewBox-aware, jsdom-safe) and exposes the
 * visible index range for clamping.
 */
export function useCrosshairIndex(
  svgRef: RefObject<SVGSVGElement | null>,
  scale: XScale,
  gridMeta: PanelGridMeta,
  viewGrid: PanelGrid | null,
  tailOn: boolean,
) {
  const crosshair = useCrosshair()
  const { startIdx, endIdx } = viewGrid
    ? visibleIndexRange(viewGrid, gridMeta, tailOn)
    : { startIdx: 0, endIdx: -1 }
  const indexFromEvent = (event: { clientX: number }): number | null => {
    if (!viewGrid) {
      return null
    }
    const rect = svgRef.current?.getBoundingClientRect()
    // Scale clientX into viewBox units; guard the jsdom zero-rect case.
    const ratio = rect && rect.width > 0 ? TRACK_WIDTH / rect.width : 1
    const svgX = (event.clientX - (rect?.left ?? 0)) * ratio
    // svgX is measured from the SVG's left edge — subtract the shared label
    // gutter before converting plot pixels into offset hours.
    const offset = scale.domainStart + (svgX - LABEL_W) / scale.pxPerHour
    const idx = indexForOffset(offset, gridMeta)
    return Math.min(Math.max(idx, startIdx), endIdx)
  }
  return { crosshair, indexFromEvent, startIdx, endIdx }
}

/** Keyboard stepping shared by every track SVG (15-min / 1 h / 6 h steps). */
export function handleCrosshairKeyDown(
  event: ReactKeyboardEvent,
  crosshair: ReturnType<typeof useCrosshair>,
  startIdx: number,
  endIdx: number,
) {
  const step = event.shiftKey ? 4 : 1
  switch (event.key) {
    case 'ArrowRight':
      crosshair.commitIndex(Math.min((crosshair.index ?? startIdx) + step, endIdx))
      break
    case 'ArrowLeft':
      crosshair.commitIndex(Math.max((crosshair.index ?? startIdx) - step, startIdx))
      break
    case 'PageDown':
      event.preventDefault()
      crosshair.commitIndex(Math.min((crosshair.index ?? startIdx) + 24, endIdx))
      break
    case 'PageUp':
      event.preventDefault()
      crosshair.commitIndex(Math.max((crosshair.index ?? startIdx) - 24, startIdx))
      break
    case 'Enter':
      crosshair.toggleLock(crosshair.index ?? Math.round((startIdx + endIdx) / 2))
      break
    case 'Escape':
      crosshair.unlock()
      break
    default:
      return
  }
  event.preventDefault()
}

export interface TrackSvgProps {
  title: string
  /** Card + svg testid prefix, e.g. "track2". */
  testId: string
  ariaLabel: string
  panel: PanelData
  scenario: PanelScenario
  frame: TimezoneFrame
  tailOn: boolean
  /** Grid of the currently rendered view (zones + local offsets). */
  viewGrid: PanelGrid | null
  /** Total height of the stacked band area (above the time axis). */
  plotHeight: number
  /** Track 2 only: rose Duty shading inside a band. */
  dutyBand?: DutyBand
  /** HTML legend / per-curve toggle row (above the SVG). */
  legend: ReactNode
  /** Band content drawn between the reference layer and the axis layer. */
  children: ReactNode
  t: TFunc
}

export function TrackSvg({ title, testId, ariaLabel, panel, scenario, frame, tailOn,
                           viewGrid, plotHeight, dutyBand, legend, children, t }: TrackSvgProps) {
  const gridMeta = panel.grid
  const domainStart = gridMeta.start_offset_hours
  const domainEnd = tailOn ? gridMeta.tail_end_offset_hours : gridMeta.horizon_end_offset_hours
  const scale = makeXScale(domainStart, domainEnd)
  const svgRef = useRef<SVGSVGElement>(null)
  const { crosshair, indexFromEvent, startIdx, endIdx } =
    useCrosshairIndex(svgRef, scale, gridMeta, viewGrid, tailOn)

  const onPointerMove = (event: ReactMouseEvent) => {
    const idx = indexFromEvent(event)
    if (idx !== null) {
      crosshair.hoverIndex(idx)
    }
  }
  const onClick = (event: ReactMouseEvent) => {
    const idx = indexFromEvent(event)
    if (idx !== null) {
      crosshair.toggleLock(idx)
    }
  }
  const onKeyDown = (event: ReactKeyboardEvent) => {
    if (viewGrid) {
      handleCrosshairKeyDown(event, crosshair, startIdx, endIdx)
    }
  }

  const crosshairX = crosshair.index !== null && crosshair.index >= startIdx && crosshair.index <= endIdx
    ? scale.x(offsetAt(gridMeta, crosshair.index))
    : null

  const height = plotHeight + 44

  return (
    <section className="card track-card" data-testid={testId}>
      <h2 className="track-title">{title}</h2>
      <div className="legend track-legend" data-testid={`${testId}-legend`}>{legend}</div>
      <svg
        ref={svgRef}
        className="track-svg"
        viewBox={`0 0 ${TRACK_WIDTH} ${height}`}
        role="img"
        aria-label={ariaLabel}
        data-testid={`${testId}-svg`}
        data-frame={frame}
        data-grid-id={viewGrid?.grid_id ?? -1}
        tabIndex={0}
        onPointerMove={onPointerMove}
        onPointerLeave={() => crosshair.hoverIndex(null)}
        onClick={onClick}
        onKeyDown={onKeyDown}
      >
        <g data-testid="layer-zone-shading">
          <TrackZones
            scenario={scenario}
            gridMeta={gridMeta}
            viewGrid={viewGrid}
            tailOn={tailOn}
            domainStart={domainStart}
            domainEnd={domainEnd}
            scale={scale}
            plotHeight={plotHeight}
            dutyBand={dutyBand}
          />
        </g>
        <g data-testid="layer-reference">
          <line x1={scale.x(0)} x2={scale.x(0)} y1={0} y2={plotHeight} stroke="#0F172A"
            strokeDasharray="4 4" strokeWidth={1.5} data-testid="reference-line" />
          {/* anchored to the RIGHT of the t0 line so it can never collide
              with the reserved band-title row on the left */}
          <text x={scale.x(0) + 6} y={12} fontSize={11} fill="#0F172A"
            fontWeight={600} paintOrder="stroke" stroke="#FFFFFF"
            strokeWidth={3}>{t('legendReference')}</text>
          {tailOn && (
            <line x1={scale.x(gridMeta.horizon_end_offset_hours)}
              x2={scale.x(gridMeta.horizon_end_offset_hours)} y1={0} y2={plotHeight}
              stroke="#64748B" strokeDasharray="4 4" />
          )}
        </g>
        <g data-testid="layer-curves">{children}</g>
        <g data-testid="layer-axis">
          <TimeAxisTicks
            scenario={scenario}
            frame={frame}
            gridMeta={gridMeta}
            viewGrid={viewGrid}
            scale={scale}
            plotHeight={plotHeight}
            domainEnd={domainEnd}
            t={t}
          />
        </g>
        <g data-testid="layer-crosshair">
          {crosshairX !== null && (
            <line
              data-testid="crosshair"
              x1={crosshairX}
              x2={crosshairX}
              y1={0}
              y2={plotHeight}
              stroke={crosshair.locked ? '#D97706' : '#475569'}
              strokeWidth={crosshair.locked ? 1.6 : 1.1}
              strokeDasharray={crosshair.locked ? undefined : '3 3'}
            />
          )}
        </g>
      </svg>
    </section>
  )
}

/**
 * Shared white plot frame + horizontal gridlines for one band, plus the
 * left-gutter Y tick labels (right-aligned against the gutter, so axis
 * text never collides with the plot content).
 */
export function BandFrame({ top, height, yMin, yMax, ticks, format, unit }: {
  top: number
  height: number
  yMin: number
  yMax: number
  ticks: number[]
  format?: (value: number) => string
  unit?: string
}) {
  return (
    <>
      <rect x={LABEL_W} y={top} width={PLOT_W} height={height} fill="#FFFFFF"
        stroke="#E2E8F0" rx={6} />
      {ticks.map((tick) => {
        const y = top + height - ((tick - yMin) / (yMax - yMin)) * height
        return (
          <g key={`ytick-${tick}`}>
            <line x1={LABEL_W} x2={LABEL_W + PLOT_W} y1={y} y2={y} stroke="#EEF2F7" />
            <text x={LABEL_W - 8} y={y + 3.5} fontSize={10} fill="#64748B"
              textAnchor="end">{format ? format(tick) : String(tick)}{unit}</text>
          </g>
        )
      })}
    </>
  )
}

/** Small title lane above a band (reserved row: zero curve collision). */
export function BandTitle({ top, text }: { top: number; text: string }) {
  return (
    <text x={LABEL_W} y={top} fontSize={10.5} fontWeight={600} fill="#475569">
      {text}
    </text>
  )
}

/** Dashed horizontal threshold with a halo label pinned inside the right edge. */
export function ThresholdLine({ yScale, value, color, label, dash = '6 4' }: {
  yScale: { y: (value: number) => number }
  value: number
  color: string
  label: string
  dash?: string
}) {
  const y = yScale.y(value)
  return (
    <>
      <line x1={LABEL_W} x2={LABEL_W + PLOT_W} y1={y} y2={y} stroke={color}
        strokeDasharray={dash} strokeWidth={1.3} />
      <text x={LABEL_W + PLOT_W - 6} y={y - 4} fontSize={10} fontWeight={600}
        fill={color} textAnchor="end" paintOrder="stroke" stroke="#FFFFFF"
        strokeWidth={3}>{label}</text>
    </>
  )
}

/** One crosshair highlight dot on a sampled curve point. */
export function CrosshairDot({ index, xFor, yFor, color, testId, value }: {
  index: number
  xFor: (index: number) => number
  yFor: (index: number) => number | null
  color: string
  testId: string
  value: number
}) {
  const y = yFor(index)
  if (y === null || !Number.isFinite(y)) {
    return null
  }
  return (
    <circle data-testid={testId} cx={xFor(index)} cy={y} r={3.5} fill={color}
      stroke="#FFFFFF" strokeWidth={1}>
      <title>{value.toFixed(2)}</title>
    </circle>
  )
}
