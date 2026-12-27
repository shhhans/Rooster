export const HOUR_PIXEL_HEIGHT = 80
export const TOTAL_HOURS = 168
export const MIN_STRIP_HEIGHT = 6
export const HOUR_MS = 3_600_000
export const DAY_MS = 86_400_000

interface ZonedParts {
  year: number
  month: number
  day: number
  hour: number
  minute: number
  second: number
}

const formatterCache = new Map<string, Intl.DateTimeFormat>()

function partsFormatter(timeZone: string): Intl.DateTimeFormat {
  let formatter = formatterCache.get(timeZone)
  if (!formatter) {
    formatter = new Intl.DateTimeFormat('en-US', {
      timeZone,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hourCycle: 'h23',
    })
    formatterCache.set(timeZone, formatter)
  }
  return formatter
}

export function getZonedParts(utcMs: number, timeZone: string): ZonedParts {
  const parts = partsFormatter(timeZone).formatToParts(new Date(utcMs))
  const result: Record<string, number> = {}
  for (const part of parts) {
    if (part.type !== 'literal') {
      result[part.type] = Number(part.value)
    }
  }
  return {
    year: result.year ?? 0,
    month: result.month ?? 1,
    day: result.day ?? 1,
    hour: result.hour === 24 ? 0 : (result.hour ?? 0),
    minute: result.minute ?? 0,
    second: result.second ?? 0,
  }
}

export function getTimeZoneOffsetMs(utcMs: number, timeZone: string): number {
  const parts = getZonedParts(utcMs, timeZone)
  const asUtc = Date.UTC(parts.year, parts.month - 1, parts.day, parts.hour, parts.minute, parts.second)
  const truncated = Math.floor(utcMs / 1000) * 1000
  return asUtc - truncated
}

export function zonedWallTimeToUtcMs(
  year: number,
  month: number,
  day: number,
  hour: number,
  minute: number,
  timeZone: string,
): number {
  const naive = Date.UTC(year, month - 1, day, hour, minute, 0)
  let utc = naive - getTimeZoneOffsetMs(naive, timeZone)
  utc = naive - getTimeZoneOffsetMs(utc, timeZone)
  return utc
}

export function parseInstant(value: unknown, fallbackTimeZone = 'UTC'): number | null {
  if (typeof value !== 'string') return null
  const text = value.trim()
  if (!text) return null
  if (/(?:Z|[+-]\d{2}:?\d{2})$/i.test(text)) {
    const parsed = Date.parse(text)
    return Number.isFinite(parsed) ? parsed : null
  }
  const naive = /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?$/.exec(text)
  if (naive) {
    const [, year, month, day, hour = '0', minute = '0', second = '0'] = naive
    let zone = fallbackTimeZone
    try {
      new Intl.DateTimeFormat('en-US', { timeZone: zone })
    } catch {
      zone = 'UTC'
    }
    const base = zonedWallTimeToUtcMs(
      Number(year),
      Number(month),
      Number(day),
      Number(hour),
      Number(minute),
      zone,
    )
    return base + Number(second) * 1000
  }
  const parsed = Date.parse(text)
  return Number.isFinite(parsed) ? parsed : null
}

export function toIso(ms: number): string {
  return new Date(ms).toISOString()
}

export function pad2(value: number): string {
  return String(value).padStart(2, '0')
}

export function localDateString(utcMs: number, timeZone: string): string {
  const parts = getZonedParts(utcMs, timeZone)
  return `${parts.year}-${pad2(parts.month)}-${pad2(parts.day)}`
}

export function addDaysToDateString(date: string, offsetDays: number): string {
  const [year, month, day] = date.split('-').map(Number)
  const shifted = new Date(Date.UTC(year, (month || 1) - 1, (day || 1) + offsetDays))
  return `${shifted.getUTCFullYear()}-${pad2(shifted.getUTCMonth() + 1)}-${pad2(shifted.getUTCDate())}`
}

export function zonedMidnightUtcMs(date: string, timeZone: string): number {
  const [year, month, day] = date.split('-').map(Number)
  return zonedWallTimeToUtcMs(year, month || 1, day || 1, 0, 0, timeZone)
}

export function zonedTimeUtcMs(date: string, hour: number, minute: number, timeZone: string): number {
  const [year, month, day] = date.split('-').map(Number)
  return zonedWallTimeToUtcMs(year, month || 1, day || 1, hour, minute, timeZone)
}

export function formatTimeHM(iso: string, timeZone: string): string {
  const ms = parseInstant(iso, timeZone)
  if (ms === null) return '--:--'
  const parts = getZonedParts(ms, timeZone)
  return `${pad2(parts.hour)}:${pad2(parts.minute)}`
}

export function formatDatetimeLocal(iso: string, timeZone: string): string {
  const ms = parseInstant(iso, timeZone)
  if (ms === null) return ''
  const parts = getZonedParts(ms, timeZone)
  return `${parts.year}-${pad2(parts.month)}-${pad2(parts.day)}T${pad2(parts.hour)}:${pad2(parts.minute)}`
}

export function parseDatetimeLocal(value: string, timeZone: string): string | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?$/.exec(value.trim())
  if (!match) return null
  const ms = zonedWallTimeToUtcMs(
    Number(match[1]),
    Number(match[2]),
    Number(match[3]),
    Number(match[4]),
    Number(match[5]),
    timeZone,
  )
  if (!Number.isFinite(ms)) return null
  return new Date(ms + Number(match[6] ?? '0') * 1000).toISOString()
}

export function formatRange(startIso: string, endIso: string, timeZone: string): string {
  return `${formatTimeHM(startIso, timeZone)} – ${formatTimeHM(endIso, timeZone)}`
}

export function formatMonthDay(utcMs: number, timeZone: string): string {
  const parts = getZonedParts(utcMs, timeZone)
  return `${parts.month}月${parts.day}日`
}

export function formatHeaderDate(utcMs: number, timeZone: string): string {
  try {
    return new Intl.DateTimeFormat('zh-CN', {
      timeZone,
      month: 'long',
      day: 'numeric',
      weekday: 'short',
    }).format(new Date(utcMs))
  } catch {
    return new Intl.DateTimeFormat('zh-CN', {
      month: 'long',
      day: 'numeric',
      weekday: 'short',
    }).format(new Date(utcMs))
  }
}

export function formatDuration(minutes: number): string {
  const rounded = Math.max(0, Math.round(minutes))
  const hours = Math.floor(rounded / 60)
  const mins = rounded % 60
  if (hours === 0) return `${mins}m`
  if (mins === 0) return `${hours}h`
  return `${hours}h${mins}m`
}

export function timeToPixelY(iso: string, originMs: number, timeZone: string, pixelPerHour = HOUR_PIXEL_HEIGHT): number {
  const ms = parseInstant(iso, timeZone)
  if (ms === null) return 0
  return ((ms - originMs) / HOUR_MS) * pixelPerHour
}
