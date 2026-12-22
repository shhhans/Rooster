/**
 * Shared time axis ticks for Track 1–5: identical tick computation, Home /
 * Local / UTC frame labels and day labels, so every track's X axis is
 * pixel-aligned and collision-free (12 h spacing on the shared lattice).
 */
import type { PanelGrid, PanelGridMeta, PanelScenario, TimezoneFrame } from '../types'
import type { TFunc } from '../i18n'
import { dayLabel, formatTick, frameOffsetMinutes } from '../format'
import { LABEL_W, PLOT_W, type XScale } from '../trackLayout'

export function TimeAxisTicks({ scenario, frame, gridMeta, viewGrid, scale,
                                plotHeight, domainEnd, t }: {
  scenario: PanelScenario
  frame: TimezoneFrame
  gridMeta: PanelGridMeta
  viewGrid: PanelGrid | null
  scale: XScale
  plotHeight: number
  domainEnd: number
  t: TFunc
}) {
  const referenceMs = Date.parse(scenario.reference_time_utc)
  const ticks: number[] = []
  for (let tick = gridMeta.start_offset_hours; tick <= domainEnd + 1e-9; tick += 12) {
    ticks.push(Math.round(tick * 100) / 100)
  }
  return (
    <>
      {ticks.map((tick) => {
        const offsetMinutes = frameOffsetMinutes(
          scenario, frame, tick, referenceMs,
          viewGrid?.local_offset_minutes ?? null,
          gridMeta.start_offset_hours, gridMeta.step_minutes / 60)
        const label = formatTick(referenceMs + tick * 3_600_000, offsetMinutes)
        const day = dayLabel(tick)
        // zero-overlap hard requirement: a tick label must never extend past
        // the right edge of the shared viewBox (the domain-end tick sits on
        // the border) — keep its gridline, drop the clipped text.
        const hasRoom = scale.x(tick) + 3 + 68 <= LABEL_W + PLOT_W
        return (
          <g key={`tick-${tick}`} data-testid={`axis-tick-${tick}`}>
            <line x1={scale.x(tick)} x2={scale.x(tick)} y1={plotHeight} y2={plotHeight + 6}
              stroke="#64748B" />
            {hasRoom && (
              <text x={scale.x(tick) + 3} y={plotHeight + 15} fontSize={10}
                fill="#64748B">{label}</text>
            )}
            {hasRoom && day && (
              <text x={scale.x(tick) + 3} y={plotHeight + 26} fontSize={10}
                fontWeight={700} fill="#0F172A">{day}</text>
            )}
          </g>
        )
      })}
      <text x={LABEL_W + 2} y={plotHeight + 40} fontSize={10} fill="#64748B">
        {t(`axisFrame${frame === 'utc' ? 'Utc' : frame === 'local' ? 'Local' : 'Home'}` as
          'axisFrameHome' | 'axisFrameLocal' | 'axisFrameUtc')}
      </text>
    </>
  )
}
