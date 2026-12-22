/**
 * Track 1 — Schedule & Sleep Swimlanes (high-DPI responsive SVG).
 *
 * Renders the shared 15-min-aligned timeline: history zone, Reference Time
 * line, planning window, optional 144 h Recovery Tail zone, Duty flights with
 * airport-pair labels, fixed Commitments, actual history sleep, and the
 * dual-arm sleep lanes (baseline forest-green, comparison cobalt-blue; Raw
 * mode failing blocks get coral borders + FAIL badges), over local daytime
 * window shading and dual-gate eligible shading. Narrow blocks degrade
 * gracefully: inline text only when it fits, <title> tooltips always.
 *
 * Slice 2 (Issue #32): the track consumes the shared layout contract
 * (`trackLayout.ts`) so its plot geometry is pixel-identical to Tracks 2–5,
 * renders the shared zone-shading / time-axis layers via the same components,
 * participates in the synchronized cross-track crosshair (pointer / click /
 * keyboard), and supports single-arm focus (baseline lane hidden).
 *
 * Paint-order invariant (Standards fix B1, PR #33 R1 review): the SVG is
 * composed of strictly ordered layers —
 *   1. `layer-lane-bases`  opaque white lane frames (painted FIRST),
 *   2. `layer-zone-shading` semi-transparent history / 144 h tail /
 *      local-daytime / dual-gate shading on top of the frames,
 *   3. `layer-reference`   Reference Time + horizon-end lines,
 *   4. `layer-bars`        Duty / Commitment / sleep blocks,
 *   5. `layer-axis`        time ticks,
 *   6. `layer-crosshair`   synchronized crosshair (topmost).
 * The layer groups carry stable testids so the DOM order is asserted in
 * tests — shading must never regress behind the opaque lane frames again.
 *
 * Layout polish (PR #33 acceptance round): the left label gutter is wide
 * enough for every EN / 中文 lane label (long labels wrap onto two lines
 * instead of clipping), sleep blocks use a spacious two-line layout —
 * ``11.7h · SE 99%`` on line 1 and a clear PASS / FAIL badge on line 2 —
 * with taller lanes so nothing touches the block's bottom edge, and the
 * history / 144 h tail zones are semi-transparent so the lane separators
 * stay visible beneath them.
 */
import { useEffect, useRef, useState } from 'react'
import type { MouseEvent as ReactMouseEvent } from 'react'
import type { BlockSpan, PanelData, PanelScenario, PanelView, SleepBlockDiagnostics,
  TimezoneFrame } from '../types'
import type { TFunc } from '../i18n'
import type { ViewMode } from '../PhysiologyPanelApp'
import { LABEL_W, PLOT_W, makeXScale } from '../trackLayout'
import { TimeAxisTicks } from './TimeAxis'
import { TrackZones } from './TrackZones'
import { useCrosshairIndex, handleCrosshairKeyDown } from './TrackSvg'

const WIDTH = LABEL_W + PLOT_W
const LANE_GAP = 6

interface Lane {
  key: string
  label: string
  height: number
}

const COLORS = {
  dutyFill: '#FEE2E2',
  dutyStroke: '#DC2626',
  dutyText: '#B91C1C',
  commitmentFill: '#E0E7FF',
  commitmentStroke: '#6366F1',
  commitmentText: '#4338CA',
  actualFill: '#CBD5E1',
  actualStroke: '#94A3B8',
  baselineFill: '#2F7A3E',
  baselineText: '#FFFFFF',
  comparisonFill: '#3B6EF6',
  comparisonFailFill: '#FEF2F2',
  comparisonFailStroke: '#DC2626',
  comparisonText: '#FFFFFF',
  failText: '#B91C1C',
  daytimeFill: '#FEF3C7',
  dualGateFill: '#E0E7FF',
  historyFill: '#F1F5F9',
  tailFill: '#FFF7ED',
  axis: '#64748B',
  grid: '#E2E8F0',
  reference: '#0F172A',
}

/** Split a lane label at its parenthesized qualifier onto two display lines. */
function splitLaneLabel(label: string): [string, string | null] {
  const asciiParen = label.indexOf(' (')
  if (asciiParen >= 0) {
    return [label.slice(0, asciiParen), label.slice(asciiParen + 1)]
  }
  const fullParen = label.indexOf('（')
  if (fullParen >= 0) {
    return [label.slice(0, fullParen), label.slice(fullParen)]
  }
  return [label, null]
}

/**
 * Shared hover-card rows for one Sleep Block, used by both the baseline and
 * the comparison arm (R4 fix: single source, honest rendering). Any null
 * `planned_hours` / `sol_minutes` / `sleep_efficiency` renders as '—' —
 * exactly like the inline bars — and is never fabricated into
 * '0.0 h planned' or 'SE 0%'.
 */
function buildSleepHoverRows(block: BlockSpan,
                             diag: SleepBlockDiagnostics | null | undefined,
                             t: TFunc): string[] {
  const planned = block.planned_hours == null
    ? '—'
    : t('tooltipPlanned', block.planned_hours.toFixed(1))
  const sol = diag?.sol_minutes == null
    ? '—'
    : t('tooltipSolMinutes', diag.sol_minutes.toFixed(1))
  const se = diag?.sleep_efficiency == null
    ? '—'
    : t('tooltipSePercent', String(Math.round(diag.sleep_efficiency * 100)))
  return [
    `${block.start_utc} → ${block.end_utc}`,
    `${planned} · ${sol} · ${se}`,
    diag && !diag.passed
      ? `${t('fail')}: ${diag.failure_reasons.map((reason) => reason.code).join(', ')}`
      : t('pass'),
  ]
}

export function Track1Swimlanes({ panel, scenario, baselineView, view, mode, frame,
                                  tailOn, armFocus, t }: {
  panel: PanelData
  scenario: PanelScenario
  baselineView: PanelView | null
  view: PanelView | null
  mode: ViewMode
  frame: TimezoneFrame
  tailOn: boolean
  armFocus: 'both' | 'focus'
  t: TFunc
}) {
  const gridMeta = panel.grid
  const domainStart = gridMeta.start_offset_hours
  const domainEnd = tailOn ? gridMeta.tail_end_offset_hours : gridMeta.horizon_end_offset_hours
  const scale = makeXScale(domainStart, domainEnd)
  const x = scale.x
  const pxPerHour = scale.pxPerHour

  const lanes: Lane[] = [
    { key: 'duty', label: t('laneDuty'), height: 32 },
    { key: 'commitments', label: t('laneCommitments'), height: 22 },
    { key: 'actual', label: t('laneActualSleep'), height: 24 },
    { key: 'baseline', label: t('laneBaseline'), height: 36 },
    { key: 'comparison', label: t('laneComparison'), height: 36 },
  ].filter((lane) => (lane.key !== 'commitments' || scenario.commitments.length > 0)
    && (lane.key !== 'baseline' || armFocus === 'both')
    && (lane.key !== 'comparison' || view !== null))

  const viewGrid = (view ?? baselineView) ? panel.grids[(view ?? baselineView)!.grid_id] : null
  const laneTop = (index: number) =>
    lanes.slice(0, index).reduce((sum, lane) => sum + lane.height + LANE_GAP, 0)
  const plotHeight = laneTop(lanes.length)
  // 44 px below the bands: tick row (15) + day row (26) + frame caption (40)
  // share the reserved bottom strip with zero clipping (shared with Tracks 2–5).
  const height = plotHeight + 44

  // Instant hover detail card (acceptance suggestion): blocks show the key
  // inline readout compactly and reveal the full diagnostics on hover.
  const containerRef = useRef<HTMLElement>(null)
  const [hover, setHover] = useState<{ left: number; top: number; title: string;
    rows: string[] } | null>(null)
  const showHover = (event: ReactMouseEvent, title: string, rows: string[]) => {
    const rect = containerRef.current?.getBoundingClientRect()
    if (!rect) {
      return
    }
    const rawLeft = event.clientX - rect.left + 14
    const clampedLeft = Math.min(rawLeft, Math.max(rect.width - 280, 8))
    setHover({ left: clampedLeft, top: Math.max(event.clientY - rect.top + 14, 4),
      title, rows })
  }
  const hideHover = () => setHover(null)

  // Any scenario / sample / view / mode / tail switch clears a lingering
  // hover card so it can never keep showing the previous selection's data
  // (R4 fix: the view object identity changes on every sample switch, even
  // when a fallback sample shares the previous sample's deduplicated grid).
  const scenarioId = scenario.scenario_id
  const viewId = view?.grid_id ?? -1
  const baselineViewId = baselineView?.grid_id ?? -1
  const viewRef = view ?? null
  const baselineRef = baselineView ?? null
  useEffect(() => {
    setHover(null)
  }, [scenarioId, viewRef, baselineRef, viewId, baselineViewId, mode, tailOn])

  const viewBlocks = view?.blocks ?? []
  const diagnosticsById = new Map<string, SleepBlockDiagnostics>()
  for (const block of view?.sleep_blocks ?? []) {
    diagnosticsById.set(block.block_id, block)
  }
  const baselineDiagnostics = new Map<string, SleepBlockDiagnostics>()
  for (const block of baselineView?.sleep_blocks ?? []) {
    baselineDiagnostics.set(block.block_id, block)
  }

  const dutyBlocks = scenario.duties.filter(
    (duty) => tailOn || duty.end_offset_hours <= domainEnd + 1e-9)

  // Synchronized cross-track crosshair (shared 15-min lattice index).
  const svgRef = useRef<SVGSVGElement>(null)
  const { crosshair, indexFromEvent, startIdx, endIdx } =
    useCrosshairIndex(svgRef, scale, gridMeta, viewGrid, tailOn)
  const crosshairX = crosshair.index !== null && crosshair.index >= startIdx
    && crosshair.index <= endIdx
    ? x(gridMeta.start_offset_hours + crosshair.index * (gridMeta.step_minutes / 60))
    : null

  const renderLaneLabel = (lane: Lane, top: number) => {
    const [head, qualifier] = splitLaneLabel(lane.label)
    if (!qualifier) {
      return (
        <text x={4} y={top + lane.height / 2 + 4} fontSize={11}
          fill={COLORS.axis}>{head}</text>
      )
    }
    return (
      <text x={4} y={top + lane.height / 2 - 2} fontSize={11} fill={COLORS.axis}>
        {head}
        <tspan x={4} dy={11} fontSize={9.5}>{qualifier}</tspan>
      </text>
    )
  }

  return (
    <section className="card track1" data-testid="track1" ref={containerRef}>
      <h2 className="track-title">{t('track1Title')}</h2>
      <div className="legend" data-testid="track1-legend">
        <LegendChip color={COLORS.dutyFill} stroke={COLORS.dutyStroke} label={t('legendDuty')} />
        <LegendChip color={COLORS.commitmentFill} stroke={COLORS.commitmentStroke} label={t('legendCommitment')} />
        <LegendChip color={COLORS.daytimeFill} label={t('legendDaytime')} />
        <LegendChip color={COLORS.dualGateFill} label={t('legendDualGate')} />
        {armFocus === 'both' && (
          <LegendChip color={COLORS.baselineFill} label={t('legendSleepBaseline')} />
        )}
        {view && <LegendChip color={COLORS.comparisonFill} label={t('legendSleepComparison')} />}
        {view && <LegendChip color={COLORS.comparisonFailFill} stroke={COLORS.comparisonFailStroke} label={t('legendSleepFail')} />}
        <LegendChip color={COLORS.historyFill} label={t('legendHistory')} />
        {tailOn && <LegendChip color={COLORS.tailFill} label={t('legendTail')} />}
        <span className="legend-item"><span className="legend-line" /> {t('legendReference')}</span>
      </div>
      <svg
        className="track1-svg"
        viewBox={`0 0 ${WIDTH} ${height}`}
        role="img"
        aria-label={t('track1Title')}
        data-testid="track1-svg"
        data-frame={frame}
        data-grid-id={viewGrid?.grid_id ?? -1}
        tabIndex={0}
        ref={svgRef}
        onPointerMove={(event) => {
          const idx = indexFromEvent(event)
          if (idx !== null) {
            crosshair.hoverIndex(idx)
          }
        }}
        onPointerLeave={() => crosshair.hoverIndex(null)}
        onClick={(event) => {
          const idx = indexFromEvent(event)
          if (idx !== null) {
            crosshair.toggleLock(idx)
          }
        }}
        onKeyDown={(event) => {
          if (viewGrid) {
            handleCrosshairKeyDown(event, crosshair, startIdx, endIdx)
          }
        }}
      >
        {/* Layer 1 — opaque white lane frames, painted first so the
            semi-transparent zone shading above them stays visible. */}
        <g data-testid="layer-lane-bases">
          {lanes.map((lane, index) => {
            const top = laneTop(index)
            return (
              <g key={lane.key} data-testid={`lane-${lane.key}`}>
                {renderLaneLabel(lane, top)}
                <rect x={LABEL_W} y={top} width={PLOT_W} height={lane.height}
                  fill="#FFFFFF" stroke={COLORS.grid} rx={6} />
              </g>
            )
          })}
        </g>

        {/* Layer 2 — semi-transparent zone shading spanning the lane area:
            history zone, optional 144 h tail, local daytime windows and the
            dual-gate eligible windows. Painted AFTER the lane frames and
            BEFORE any bar or reference line; the fills stay translucent so
            the lane separators beneath them remain visible. */}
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
          />
        </g>

        {/* Layer 3 — Reference Time line + horizon end line. */}
        <g data-testid="layer-reference">
          <line x1={x(0)} x2={x(0)} y1={0} y2={plotHeight} stroke={COLORS.reference}
            strokeDasharray="4 4" strokeWidth={1.5} data-testid="reference-line" />
          <text x={x(0) - 5} y={12} fontSize={11} fill={COLORS.reference}
            fontWeight={600} textAnchor="end">{t('legendReference')}</text>
          {tailOn && (
            <line x1={x(gridMeta.horizon_end_offset_hours)}
              x2={x(gridMeta.horizon_end_offset_hours)} y1={0} y2={plotHeight}
              stroke={COLORS.axis} strokeDasharray="4 4" />
          )}
        </g>

        {/* Layer 4 — data bars: Duty, Commitments, actual sleep, dual-arm
            sleep blocks. Always on top of the shading. */}
        <g data-testid="layer-bars">
          {dutyBlocks.map((duty, index) => {
            const top = laneTop(0)
            const width = (duty.end_offset_hours - duty.start_offset_hours) * pxPerHour
            const wide = width >= 92
            const text = wide
              ? (duty.flight_id ? `${duty.label} ${duty.flight_id}` : duty.label)
              : (width >= 52 ? duty.label.replace(/ → /g, '→') : '')
            return (
              <g key={duty.id} data-testid={`duty-block-${index}`}
                onMouseEnter={(event) => showHover(event,
                  `${duty.label}${duty.flight_id ? ` ${duty.flight_id}` : ''} · ${t('laneDuty')}`,
                  [`${duty.start_utc} → ${duty.end_utc}`,
                    `${(duty.end_offset_hours - duty.start_offset_hours).toFixed(2)} h`])}
                onMouseLeave={hideHover}>
                <rect x={x(duty.start_offset_hours) + 1} y={top + 4}
                  width={Math.max(width - 2, 3)} height={lanes[0].height - 8}
                  fill={COLORS.dutyFill} stroke={COLORS.dutyStroke} rx={5} />
                {text && (
                  <text x={x(duty.start_offset_hours) + 7} y={top + 19} fontSize={11}
                    fill={COLORS.dutyText}>{text}</text>
                )}
              </g>
            )
          })}

          {scenario.commitments.map((commitment, index) => {
            const laneIndex = lanes.findIndex((lane) => lane.key === 'commitments')
            const top = laneTop(laneIndex)
            const width = (commitment.end_offset_hours - commitment.start_offset_hours) * pxPerHour
            return (
              <g key={commitment.id} data-testid={`commitment-block-${index}`}
                onMouseEnter={(event) => showHover(event, commitment.label, [
                  commitment.locked ? t('commitmentFixed') : t('commitmentFlexible'),
                  `${commitment.start_utc} → ${commitment.end_utc}`])}
                onMouseLeave={hideHover}>
                <rect x={x(commitment.start_offset_hours) + 1} y={top + 3}
                  width={Math.max(width - 2, 3)} height={lanes[laneIndex].height - 6}
                  fill={COLORS.commitmentFill} stroke={COLORS.commitmentStroke} rx={4} />
                {width >= 80 && (
                  <text x={x(commitment.start_offset_hours) + 6} y={top + 14} fontSize={10}
                    fill={COLORS.commitmentText}>{commitment.label}</text>
                )}
              </g>
            )
          })}

          {scenario.actual_sleep_history.map((span, index) => {
            const laneIndex = lanes.findIndex((lane) => lane.key === 'actual')
            const top = laneTop(laneIndex)
            const width = (span.end_offset_hours - span.start_offset_hours) * pxPerHour
            return (
              <g key={span.id} data-testid={`actual-sleep-${index}`}
                onMouseEnter={(event) => showHover(event,
                  span.source === 'synthetic_pre_t0' ? 'Synthetic pre-t0 sleep' : t('laneActualSleep'),
                  [`${span.start_utc} → ${span.end_utc}`,
                    `${(span.end_offset_hours - span.start_offset_hours).toFixed(2)} h`])}
                onMouseLeave={hideHover}>
                <title>{span.source === 'synthetic_pre_t0' ? 'Synthetic pre-t0 sleep' : t('laneActualSleep')}</title>
                <rect x={x(span.start_offset_hours) + 1} y={top + 3}
                  width={Math.max(width - 2, 3)} height={lanes[laneIndex].height - 6}
                  fill={COLORS.actualFill} stroke={COLORS.actualStroke} rx={4} />
              </g>
            )
          })}

          {/* baseline sleep lane (always the effective plan) */}
          {armFocus === 'both' && (baselineView?.blocks ?? []).map((block, index) => {
            const laneIndex = lanes.findIndex((lane) => lane.key === 'baseline')
            const top = laneTop(laneIndex)
            const diag = baselineDiagnostics.get(block.id)
            return (
              <SleepRect
                key={`base-${block.id}-${index}`}
                x={x(block.start_offset_hours)} y={top} width={Math.max((block.end_offset_hours - block.start_offset_hours) * pxPerHour - 2, 3)}
                height={lanes[laneIndex].height - 8}
                fill={COLORS.baselineFill} textColor={COLORS.baselineText}
                planned={block.planned_hours}
                efficiency={diag?.sleep_efficiency ?? null}
                passed={diag?.passed ?? true}
                testId={`baseline-sleep-block-${index}`}
                tooltip={`${t('laneBaseline')} · ${block.start_utc} → ${block.end_utc}`}
                onEnter={(event) => showHover(event, t('laneBaseline'),
                  buildSleepHoverRows(block, diag, t))}
                onLeave={hideHover}
                t={t}
              />
            )
          })}

          {/* comparison sleep lane (Raw native plan in Raw mode, effective otherwise) */}
          {viewBlocks.map((block, index) => {
            const laneIndex = lanes.findIndex((lane) => lane.key === 'comparison')
            const top = laneTop(laneIndex)
            const diag = diagnosticsById.get(block.id)
            const failing = mode === 'raw' && diag ? !diag.passed : false
            return (
              <SleepRect
                key={`comp-${block.id}-${index}`}
                x={x(block.start_offset_hours)} y={top}
                width={Math.max((block.end_offset_hours - block.start_offset_hours) * pxPerHour - 2, 3)}
                height={lanes[laneIndex].height - 8}
                fill={failing ? COLORS.comparisonFailFill : COLORS.comparisonFill}
                stroke={failing ? COLORS.comparisonFailStroke : undefined}
                dash={failing}
                textColor={failing ? COLORS.failText : COLORS.comparisonText}
                planned={block.planned_hours}
                efficiency={diag?.sleep_efficiency ?? null}
                passed={diag?.passed ?? true}
                testId={`comparison-sleep-block-${index}`}
                tooltip={`${t('laneComparison')} (${mode === 'raw' ? t('raw') : t('effective')}) · ${block.start_utc} → ${block.end_utc}`}
                onEnter={(event) => showHover(event,
                  `${t('laneComparison')} (${mode === 'raw' ? t('raw') : t('effective')})`,
                  buildSleepHoverRows(block, diag, t))}
                onLeave={hideHover}
                t={t}
              />
            )
          })}
        </g>

        {/* Layer 5 — time axis (shared component, identical to Tracks 2–5). */}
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

        {/* Layer 6 — synchronized crosshair, topmost. */}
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
      {hover && (
        <div className="track1-tooltip" data-testid="track1-tooltip" role="tooltip"
          style={{ left: hover.left, top: hover.top }}>
          <div className="track1-tooltip-title">{hover.title}</div>
          {hover.rows.map((row) => (
            <div key={row} className="track1-tooltip-row">{row}</div>
          ))}
        </div>
      )}
    </section>
  )
}

function SleepRect({ x, y, width, height, fill, stroke, dash, textColor, planned,
                     efficiency, passed, testId, tooltip, onEnter, onLeave, t }: {
  x: number
  y: number
  width: number
  height: number
  fill: string
  stroke?: string
  dash?: boolean
  textColor: string
  planned: number | null
  efficiency: number | null
  passed: boolean
  testId: string
  tooltip: string
  onEnter?: (event: ReactMouseEvent) => void
  onLeave?: () => void
  t: TFunc
}) {
  // Compact two-line layout inside a 36 px lane (compactness round):
  //   wide blocks   -> line 1 "11.7h · SE 99%", line 2 PASS / FAIL badge;
  //   medium blocks -> line 1 "8.0h", line 2 badge (SE lives in the tooltip);
  //   narrow blocks -> no inline text, hover card only.
  // Every line sits strictly inside the block rect: zero bottom-edge
  // clipping, zero overlap, in EN and 中文, for PASS and FAIL alike.
  const darkFill = textColor === '#FFFFFF'
  const canBadge = width >= 44
  const canCombined = width >= 66 && efficiency !== null
  const canHours = width >= 22
  const hours = planned === null ? '—' : planned.toFixed(1)
  const se = efficiency === null ? null : Math.round(efficiency * 100)
  // Honest null rendering inline (R4): a null planned duration renders '—'
  // exactly like the hover card, never a fabricated '0.0h'.
  const line1 = canCombined ? `${hours}h · SE ${se}%`
    : planned === null ? '—' : `${hours}h`
  const badgeText = passed ? t('pass') : t('fail')
  const badgeBg = passed ? (darkFill ? 'rgba(255,255,255,0.28)' : '#DCFCE7')
    : '#FEE2E2'
  const badgeColor = passed ? (darkFill ? '#FFFFFF' : '#15803D') : COLORS.failText
  const badgeStroke = passed ? undefined : COLORS.failText
  return (
    <g data-testid={testId} onMouseEnter={onEnter} onMouseLeave={onLeave}>
      <title>{`${tooltip} · ${hours} h${se !== null ? ` · SE ${se}%` : ''} · ${passed ? t('pass') : t('fail')}`}</title>
      <rect x={x + 1} y={y + 4} width={width} height={height} fill={fill}
        stroke={stroke} strokeDasharray={dash ? '5 3' : undefined} rx={5} />
      {canHours && (
        <text x={x + 7} y={y + 15} fontSize={9.5} fontWeight={700}
          fill={textColor}
          textLength={canCombined ? Math.max(width - 14, 10) : undefined}
          lengthAdjust={canCombined ? 'spacing' : undefined}>{line1}</text>
      )}
      {canBadge && (
        <g data-testid={`${testId}-badge`}>
          <rect x={x + 6} y={y + 18} width={34} height={11} rx={5.5}
            fill={badgeBg} stroke={badgeStroke} />
          <text x={x + 23} y={y + 26} fontSize={8.5} fontWeight={800}
            textAnchor="middle" fill={badgeColor}>{badgeText}</text>
        </g>
      )}
    </g>
  )
}

function LegendChip({ color, stroke, label }: { color: string; stroke?: string; label: string }) {
  return (
    <span className="legend-item">
      <span className="legend-chip" style={stroke
        ? { background: color, borderColor: stroke }
        : { background: color }} />
      {label}
    </span>
  )
}
