/**
 * Formatting helpers: timezone-offset resolution and time-axis labels for the
 * Home / Local / UTC frames. All instants are expressed as grid
 * `offset_hours` relative to the scenario Reference Time (t0); the frame only
 * changes the UTC offset applied when rendering a tick.
 */
import type { Lang, PanelScenario, TimezoneFrame } from './types'

const offsetCache = new Map<string, number>()

/** UTC offset (minutes) of an IANA zone at one UTC instant. */
export function zoneOffsetMinutes(zone: string, utcMs: number): number {
  const bucket = Math.floor(utcMs / 3_600_000)
  const cacheKey = `${zone}@${bucket}`
  const cached = offsetCache.get(cacheKey)
  if (cached !== undefined) {
    return cached
  }
  let minutes = 0
  try {
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone: zone,
      timeZoneName: 'longOffset',
    }).formatToParts(new Date(utcMs))
    const name = parts.find((part) => part.type === 'timeZoneName')?.value ?? 'GMT+00:00'
    const match = /GMT([+-])(\d{2}):(\d{2})/.exec(name)
    minutes = match
      ? (match[1] === '-' ? -1 : 1) * (Number(match[2]) * 60 + Number(match[3]))
      : 0
  } catch {
    minutes = 0
  }
  offsetCache.set(cacheKey, minutes)
  return minutes
}

/** Per-instant display offset (minutes) for a timezone frame. */
export function frameOffsetMinutes(
  scenario: PanelScenario,
  frame: TimezoneFrame,
  offsetHours: number,
  referenceMs: number,
  localOffsetMinutes: (number | null)[] | null,
  gridStartOffsetHours: number,
  stepHours: number,
): number {
  if (frame === 'utc') {
    return 0
  }
  if (frame === 'home') {
    return zoneOffsetMinutes(scenario.home_timezone, referenceMs + offsetHours * 3_600_000)
  }
  if (!localOffsetMinutes || localOffsetMinutes.length === 0) {
    return zoneOffsetMinutes(scenario.home_timezone, referenceMs + offsetHours * 3_600_000)
  }
  const index = Math.min(
    localOffsetMinutes.length - 1,
    Math.max(0, Math.round((offsetHours - gridStartOffsetHours) / stepHours)),
  )
  return localOffsetMinutes[index] ?? 0
}

/** "MM-DD HH:mm" of one absolute UTC instant rendered in a frame offset. */
export function formatTick(absoluteUtcMs: number, frameOffsetMin: number): string {
  const shifted = new Date(absoluteUtcMs + frameOffsetMin * 60_000)
  const mm = String(shifted.getUTCMonth() + 1).padStart(2, '0')
  const dd = String(shifted.getUTCDate()).padStart(2, '0')
  const hh = String(shifted.getUTCHours()).padStart(2, '0')
  const mi = String(shifted.getUTCMinutes()).padStart(2, '0')
  return `${mm}-${dd} ${hh}:${mi}`
}

/** Day-offset label such as `D-1`, `t0`, `D+2` for whole-day instants. */
export function dayLabel(offsetHours: number): string {
  if (Math.abs(offsetHours) < 1e-9) {
    return 't0'
  }
  const rounded = Math.round((offsetHours / 24) * 100) / 100
  if (Number.isInteger(rounded)) {
    return rounded > 0 ? `D+${rounded}` : `D${rounded}`
  }
  return ''
}

export function formatHours(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return '—'
  }
  return `${value.toFixed(digits)} h`
}

export function formatMs(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return '—'
  }
  return `${value.toFixed(digits)} ms`
}

export function formatDelta(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return '—'
  }
  const fixed = value.toFixed(digits)
  return value > 0 ? `+${fixed}` : fixed
}

export function formatStamp(iso: string | null | undefined, lang: Lang): string {
  if (!iso) {
    return '—'
  }
  const datePart = new Date(iso).toISOString().slice(0, 16).replace('T', ' ')
  return lang === 'zh' ? `${datePart} UTC` : datePart
}
