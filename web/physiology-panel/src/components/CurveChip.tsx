/**
 * Legend chips for the track legend rows (Issue #32).
 *
 * CurveChip is a pressed-state toggle button (per-curve visibility switch);
 * StaticLegendChip is a non-interactive swatch explanation. Both live in the
 * flex-wrapping HTML legend row, so label text can never collide with SVG
 * curve labels.
 */
import type { CSSProperties } from 'react'

export function CurveChip({ color, label, on, onToggle, testId, dashed }: {
  color: string
  label: string
  on: boolean
  onToggle: () => void
  testId: string
  /** Render the swatch as a dashed line (threshold-style curves). */
  dashed?: boolean
}) {
  return (
    <button
      type="button"
      className={on ? 'curve-chip' : 'curve-chip curve-chip-off'}
      data-testid={testId}
      aria-pressed={on}
      onClick={onToggle}
    >
      {dashed ? (
        <span className="curve-swatch curve-swatch-line" style={{ borderTopColor: color }} />
      ) : (
        <span className="curve-swatch" style={{ background: color, opacity: on ? 1 : 0.35 }} />
      )}
      {label}
    </button>
  )
}

export function StaticLegendChip({ color, label, dashed, style }: {
  color?: string
  label: string
  dashed?: boolean
  style?: CSSProperties
}) {
  return (
    <span className="legend-item" style={style}>
      {dashed ? (
        <span className="curve-swatch curve-swatch-line"
          style={{ borderTopColor: color ?? '#475569' }} />
      ) : (
        <span className="legend-chip" style={{ background: color ?? '#CBD5E1' }} />
      )}
      {label}
    </span>
  )
}
