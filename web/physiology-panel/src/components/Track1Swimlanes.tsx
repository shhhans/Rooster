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
 * Paint-order invariant (Standards fix B1, PR #33 R1 review): the SVG is
 * composed of strictly ordered layers —
 *   1. `layer-lane-bases`  opaque white lane frames (painted FIRST),
 *   2. `layer-zone-shading` semi-transparent history / 144 h tail /
 *      local-daytime / dual-gate shading on top of the frames,
 *   3. `layer-reference`   Reference Time + horizon-end lines,
 *   4. `layer-bars`        Duty / Commitment / sleep blocks,
 *   5. `layer-axis`        time ticks.
 * The layer groups carry stable testids so the DOM order is asserted in
 * tests — shading must never regress behind the opaque lane frames again.
 */
import type { PanelData, PanelScenario, PanelView, SleepBlockDiagnostics, TimezoneFrame } from '../types'
import type { TFunc } from '../i18n'
import type { ViewMode } from '../PhysiologyPanelApp'
import { dayLabel, formatTick, frameOffsetMinutes } from '../format'

const LABEL_W = 128
const PLOT_W = 1040
const WIDTH = LABEL_W + PLOT_W
const LANE_GAP = 8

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

export function Track1Swimlanes({ panel, scenario, baselineView, view, mode, frame,
                                  tailOn, t }: {
  panel: PanelData
  scenario: PanelScenario
  baselineView: PanelView | null
  view: PanelView | null
  mode: ViewMode
  frame: TimezoneFrame
  tailOn: boolean
  t: TFunc
}) {
  const gridMeta = panel.grid
  const domainStart = gridMeta.start_offset_hours
  const domainEnd = tailOn ? gridMeta.tail_end_offset_hours : gridMeta.horizon_end_offset_hours
  const referenceMs = Date.parse(scenario.reference_time_utc)
  const pxPerHour = PLOT_W / (domainEnd - domainStart)
  const x = (offsetHours: number) => LABEL_W + (offsetHours - domainStart) * pxPerHour

  const lanes: Lane[] = [
    { key: 'duty', label: t('laneDuty'), height: 36 },
    { key: 'commitments', label: t('laneCommitments'), height: 26 },
    { key: 'actual', label: t('laneActualSleep'), height: 28 },
    { key: 'baseline', label: t('laneBaseline'), height: 36 },
    { key: 'comparison', label: t('laneComparison'), height: 36 },
  ].filter((lane) => lane.key !== 'commitments' || scenario.commitments.length > 0)

  const viewGrid = view ? panel.grids[view.grid_id] : null
  const laneTop = (index: number) =>
    lanes.slice(0, index).reduce((sum, lane) => sum + lane.height + LANE_GAP, 0)
  const plotHeight = laneTop(lanes.length)
  const axisHeight = 34
  const height = plotHeight + axisHeight + 12

  const viewBlocks = view?.blocks ?? []
  const diagnosticsById = new Map<string, SleepBlockDiagnostics>()
  for (const block of view?.sleep_blocks ?? []) {
    diagnosticsById.set(block.block_id, block)
  }
  const baselineDiagnostics = new Map<string, SleepBlockDiagnostics>()
  for (const block of baselineView?.sleep_blocks ?? []) {
    baselineDiagnostics.set(block.block_id, block)
  }

  const ticks: number[] = []
  for (let tick = domainStart; tick <= domainEnd + 1e-9; tick += 12) {
    ticks.push(Math.round(tick * 100) / 100)
  }

  const dutyBlocks = scenario.duties.filter(
    (duty) => tailOn || duty.end_offset_hours <= domainEnd + 1e-9)

  return (
    <section className="card track1" data-testid="track1">
      <h2 className="track-title">{t('track1Title')}</h2>
      <div className="legend" data-testid="track1-legend">
        <LegendChip color={COLORS.dutyFill} stroke={COLORS.dutyStroke} label={t('legendDuty')} />
        <LegendChip color={COLORS.commitmentFill} stroke={COLORS.commitmentStroke} label={t('legendCommitment')} />
        <LegendChip color={COLORS.daytimeFill} label={t('legendDaytime')} />
        <LegendChip color={COLORS.dualGateFill} label={t('legendDualGate')} />
        <LegendChip color={COLORS.baselineFill} label={t('legendSleepBaseline')} />
        <LegendChip color={COLORS.comparisonFill} label={t('legendSleepComparison')} />
        <LegendChip color={COLORS.comparisonFailFill} stroke={COLORS.comparisonFailStroke} label={t('legendSleepFail')} />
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
      >
        {/* Layer 1 — opaque white lane frames, painted first so the
            semi-transparent zone shading above them stays visible. */}
        <g data-testid="layer-lane-bases">
          {lanes.map((lane, index) => {
            const top = laneTop(index)
            return (
              <g key={lane.key} data-testid={`lane-${lane.key}`}>
                <text x={4} y={top + lane.height / 2 + 4} fontSize={11}
                  fill={COLORS.axis}>{lane.label}</text>
                <rect x={LABEL_W} y={top} width={PLOT_W} height={lane.height}
                  fill="#FFFFFF" stroke={COLORS.grid} rx={6} />
              </g>
            )
          })}
        </g>

        {/* Layer 2 — semi-transparent zone shading spanning the lane area:
            history zone, optional 144 h tail, local daytime windows and the
            dual-gate eligible windows. Painted AFTER the lane frames and
            BEFORE any bar or reference line. */}
        <g data-testid="layer-zone-shading">
          <rect x={x(domainStart)} y={0} width={x(0) - x(domainStart)}
            height={plotHeight} fill={COLORS.historyFill} data-testid="zone-history" />
          {tailOn && (
            <rect x={x(gridMeta.horizon_end_offset_hours)} y={0}
              width={x(domainEnd) - x(gridMeta.horizon_end_offset_hours)}
              height={plotHeight} fill={COLORS.tailFill} strokeDasharray="6 4"
              stroke={COLORS.axis} data-testid="zone-tail" />
          )}
          {scenario.local_daytime_windows.map((window_, index) => {
            const start = Math.max(window_.start_offset_hours, domainStart)
            const end = Math.min(window_.end_offset_hours, domainEnd)
            return end <= start ? null : (
              <rect key={`day-${index}`} x={x(start)} y={0} width={(end - start) * pxPerHour}
                height={plotHeight} fill={COLORS.daytimeFill} opacity={0.4}
                data-testid="shading-daytime" />
            )
          })}
          {(viewGrid?.dual_gate_windows ?? []).map((window_, index) => {
            const start = Math.max(window_.start_offset_hours, domainStart)
            const end = Math.min(window_.end_offset_hours, domainEnd)
            return end <= start ? null : (
              <rect key={`gate-${index}`} x={x(start)} y={0} width={(end - start) * pxPerHour}
                height={plotHeight} fill={COLORS.dualGateFill} opacity={0.6}
                data-testid="shading-dual-gate" />
            )
          })}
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
              <g key={duty.id} data-testid={`duty-block-${index}`}>
                <title>{`${duty.label}${duty.flight_id ? ` ${duty.flight_id}` : ''} · ${duty.start_utc} → ${duty.end_utc} (Duty)`}</title>
                <rect x={x(duty.start_offset_hours) + 1} y={top + 4}
                  width={Math.max(width - 2, 3)} height={lanes[0].height - 8}
                  fill={COLORS.dutyFill} stroke={COLORS.dutyStroke} rx={5} />
                {text && (
                  <text x={x(duty.start_offset_hours) + 7} y={top + 20} fontSize={11}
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
              <g key={commitment.id} data-testid={`commitment-block-${index}`}>
                <title>{`${commitment.label} (Commitment${commitment.locked ? ', fixed' : ''})`}</title>
                <rect x={x(commitment.start_offset_hours) + 1} y={top + 3}
                  width={Math.max(width - 2, 3)} height={lanes[laneIndex].height - 6}
                  fill={COLORS.commitmentFill} stroke={COLORS.commitmentStroke} rx={4} />
                {width >= 80 && (
                  <text x={x(commitment.start_offset_hours) + 6} y={top + 17} fontSize={10}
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
              <g key={span.id} data-testid={`actual-sleep-${index}`}>
                <title>{`Actual Sleep ${span.start_utc} → ${span.end_utc}`}</title>
                <rect x={x(span.start_offset_hours) + 1} y={top + 3}
                  width={Math.max(width - 2, 3)} height={lanes[laneIndex].height - 6}
                  fill={COLORS.actualFill} stroke={COLORS.actualStroke} rx={4} />
              </g>
            )
          })}

          {/* baseline sleep lane (always the effective plan) */}
          {(baselineView?.blocks ?? []).map((block, index) => {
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
                showBadge={mode === 'raw'}
                testId={`comparison-sleep-block-${index}`}
                tooltip={`${t('laneComparison')} (${mode === 'raw' ? t('raw') : t('effective')}) · ${block.start_utc} → ${block.end_utc}`}
                t={t}
              />
            )
          })}
        </g>

        {/* Layer 5 — time axis. */}
        <g data-testid="layer-axis">
          {ticks.map((tick) => {
            const offsetMinutes = frameOffsetMinutes(
              scenario, frame, tick, referenceMs,
              viewGrid?.local_offset_minutes ?? null,
              gridMeta.start_offset_hours, gridMeta.step_minutes / 60)
            const label = formatTick(referenceMs + tick * 3_600_000, offsetMinutes)
            const day = dayLabel(tick)
            return (
              <g key={`tick-${tick}`} data-testid={`axis-tick-${tick}`}>
                <line x1={x(tick)} x2={x(tick)} y1={plotHeight} y2={plotHeight + 6}
                  stroke={COLORS.axis} />
                <text x={x(tick) + 3} y={plotHeight + 18} fontSize={10}
                  fill={COLORS.axis}>{label}</text>
                {day && (
                  <text x={x(tick) + 3} y={plotHeight + 30} fontSize={10}
                    fontWeight={700} fill={COLORS.reference}>{day}</text>
                )}
              </g>
            )
          })}
        </g>
      </svg>
    </section>
  )
}

function SleepRect({ x, y, width, height, fill, stroke, dash, textColor, planned,
                     efficiency, passed, showBadge, testId, tooltip, t }: {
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
  showBadge?: boolean
  testId: string
  tooltip: string
  t: TFunc
}) {
  // Narrow-block degradation (zero overlap): three compact lines when the
  // block is wide enough, duration only when narrower, tooltip always.
  const canBadge = width >= 44
  const canSe = width >= 44
  const canHours = width >= 22
  const hours = planned === null ? '—' : planned.toFixed(1)
  const se = efficiency === null ? null : `SE ${Math.round(efficiency * 100)}%`
  const badgeColor = passed
    ? (textColor === '#FFFFFF' ? '#E7F3E9' : '#15803D')
    : COLORS.failText
  return (
    <g data-testid={testId}>
      <title>{`${tooltip} · ${hours} h${se ? ` · ${se}` : ''} · ${passed ? t('pass') : t('fail')}`}</title>
      <rect x={x + 1} y={y + 4} width={width} height={height} fill={fill}
        stroke={stroke} strokeDasharray={dash ? '5 3' : undefined} rx={5} />
      {canHours && (
        <text x={x + 7} y={y + 16} fontSize={10} fontWeight={700}
          fill={textColor}>{`${hours} h`}</text>
      )}
      {canSe && se && (
        <text x={x + 7} y={y + 25} fontSize={9} fill={textColor}>{se}</text>
      )}
      {canBadge && (
        <text x={x + 7} y={y + 33} fontSize={9} fontWeight={800}
          fill={badgeColor}>{passed ? t('pass') : t('fail')}</text>
      )}
      {showBadge && !passed && width >= 80 && (
        <text x={x + width - 30} y={y + 16} fontSize={9} fontWeight={800}
          fill={COLORS.failText}>{t('fail')}</text>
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
