/**
 * Shared zone shading for Track 1–5, painted after opaque plot frames and
 * before reference lines / curves: history zone, optional 144 h Recovery
 * Tail, local daytime windows, dual-gate eligible windows and (Track 2 only)
 * the rose Duty shading that mirrors ADR-0001's reference-only muting.
 */
import type { PanelGrid, PanelGridMeta, PanelScenario } from '../types'
import { type XScale } from '../trackLayout'

export interface DutyBand {
  top: number
  height: number
}

export function TrackZones({ scenario, gridMeta, viewGrid, tailOn, domainStart, domainEnd,
                             scale, plotHeight, dutyBand }: {
  scenario: PanelScenario
  gridMeta: PanelGridMeta
  viewGrid: PanelGrid | null
  tailOn: boolean
  domainStart: number
  domainEnd: number
  scale: XScale
  plotHeight: number
  /** When set, Duty spans are additionally shaded (rose) inside this band. */
  dutyBand?: DutyBand
}) {
  const clip = (start: number, end: number) => ({
    start: Math.max(start, domainStart),
    end: Math.min(end, domainEnd),
  })
  return (
    <>
      <rect x={scale.x(domainStart)} y={0} width={scale.x(0) - scale.x(domainStart)}
        height={plotHeight} fill="#F1F5F9" fillOpacity={0.6} data-testid="zone-history" />
      {tailOn && (
        <rect x={scale.x(gridMeta.horizon_end_offset_hours)} y={0}
          width={scale.x(domainEnd) - scale.x(gridMeta.horizon_end_offset_hours)}
          height={plotHeight} fill="#FFF7ED" fillOpacity={0.6}
          strokeDasharray="6 4" stroke="#64748B" data-testid="zone-tail" />
      )}
      {scenario.local_daytime_windows.map((window_, index) => {
        const { start, end } = clip(window_.start_offset_hours, window_.end_offset_hours)
        return end <= start ? null : (
          <rect key={`day-${index}`} x={scale.x(start)} y={0} width={(end - start) * scale.pxPerHour}
            height={plotHeight} fill="#FEF3C7" opacity={0.4} data-testid="shading-daytime" />
        )
      })}
      {(viewGrid?.dual_gate_windows ?? []).map((window_, index) => {
        const { start, end } = clip(window_.start_offset_hours, window_.end_offset_hours)
        return end <= start ? null : (
          <rect key={`gate-${index}`} x={scale.x(start)} y={0} width={(end - start) * scale.pxPerHour}
            height={plotHeight} fill="#E0E7FF" opacity={0.6} data-testid="shading-dual-gate" />
        )
      })}
      {dutyBand && scenario.duties.map((duty, index) => {
        const { start, end } = clip(duty.start_offset_hours, duty.end_offset_hours)
        return end <= start ? null : (
          <rect key={`duty-${index}`} x={scale.x(start)} y={dutyBand.top}
            width={(end - start) * scale.pxPerHour} height={dutyBand.height}
            fill="#FEE2E2" opacity={0.28} data-testid="shading-duty" />
        )
      })}
    </>
  )
}
