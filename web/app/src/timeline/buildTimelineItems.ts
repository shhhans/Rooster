import type {
  CommitmentRecord,
  ScheduleState,
  SleepBlockRecord,
  TimelineEvent,
} from '../api/types'
import type { CropSide, TimelineCategory, TimelineItem, VisualState } from '../types/schedule'
import { parseInstant, toIso } from '../utils/time'

interface BuildTimelineInput {
  scheduleEvents: TimelineEvent[]
  sleepEvents: TimelineEvent[]
  state: ScheduleState | null
  /**
   * When provided, only flexible sleep blocks matching one of these
   * identifiers (id / event_id / block_id) float as swipe cards; every other
   * sleep block renders as a quiet strip.
   */
  floatingSleepIds?: Set<string> | null
}

interface SleepInterval {
  startMs: number
  endMs: number
}

function asText(value: unknown): string | null {
  return typeof value === 'string' && value.trim() ? value.trim() : null
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {}
}

function rawScheduleEndMs(event: TimelineEvent, startMs: number): number | null {
  const payload = asRecord(event.payload)
  let candidate: unknown
  let timeZone = event.timezone || 'UTC'
  if (event.title === 'flight') {
    candidate = payload.arrival ?? payload.end_utc ?? payload.duty_end_utc ?? event.duty_end_utc
    const destinationZone = asText(payload.destination_tz) ?? asText(payload.destination_timezone)
    if (destinationZone) timeZone = destinationZone
  } else if (event.title === 'duty') {
    candidate = payload.duty_end ?? payload.end_utc ?? event.duty_end_utc
  } else {
    candidate = payload.end_utc ?? payload.end ?? event.duty_end_utc
  }
  const endMs = parseInstant(candidate, timeZone)
  if (endMs === null || endMs <= startMs) return null
  return endMs
}

function rawSleepEndMs(event: TimelineEvent): number | null {
  const payload = asRecord(event.payload)
  const candidate = event.sleep_end_utc ?? payload.sleep_end
  return parseInstant(candidate, event.timezone || 'UTC')
}

function rawCommitmentTiming(payload: Record<string, unknown>): 'fixed' | 'flexible' {
  if (payload.timing === 'flexible') return 'flexible'
  if (payload.timing === 'fixed') return 'fixed'
  return payload.locked === false ? 'flexible' : 'fixed'
}

function rawSleepTiming(payload: Record<string, unknown>): 'fixed' | 'flexible' {
  if (payload.timing === 'fixed' || payload.timing === 'flexible') return payload.timing
  if (payload.locked === true || payload.pinned === true) return 'fixed'
  return 'flexible'
}

function classifySleep(
  timing: 'fixed' | 'flexible',
  source: string,
  actual: boolean,
): { visualState: VisualState; unlockable: boolean; locked: boolean } {
  if (actual) {
    return { visualState: 'fixed', unlockable: false, locked: true }
  }
  if (source === 'baseline' && timing !== 'fixed') {
    return { visualState: 'baseline', unlockable: false, locked: false }
  }
  if (timing === 'fixed') {
    return { visualState: 'fixed', unlockable: true, locked: true }
  }
  return { visualState: 'flexible', unlockable: false, locked: false }
}

function sleepTitle(visualState: VisualState, actual: boolean): string {
  if (actual) return '已记录睡眠'
  if (visualState === 'baseline') return '基线睡眠'
  if (visualState === 'fixed') return '锁定睡眠'
  return '睡眠安排'
}

function mergeOverlaps(intervals: SleepInterval[]): SleepInterval[] {
  const sorted = [...intervals].sort((a, b) => a.startMs - b.startMs || a.endMs - b.endMs)
  const merged: SleepInterval[] = []
  for (const interval of sorted) {
    if (interval.endMs <= interval.startMs) continue
    const previous = merged[merged.length - 1]
    if (previous && interval.startMs <= previous.endMs) {
      previous.endMs = Math.max(previous.endMs, interval.endMs)
    } else {
      merged.push({ ...interval })
    }
  }
  return merged
}

interface CropResult {
  side: CropSide
  visibleStartMs: number
  visibleEndMs: number
  hiddenStartMs: number | null
  hiddenEndMs: number | null
}

function computeSingleSideCrop(
  startMs: number,
  endMs: number,
  blockers: SleepInterval[],
): CropResult | null {
  const overlaps = blockers
    .map((blocker) => ({
      startMs: Math.max(startMs, blocker.startMs),
      endMs: Math.min(endMs, blocker.endMs),
    }))
    .filter((overlap) => overlap.endMs > overlap.startMs)
  if (overlaps.length === 0) return null
  const merged = mergeOverlaps(overlaps)
  if (merged.length !== 1) return null
  const [overlap] = merged
  // Left crop: sleep covers the beginning of the commitment.
  if (overlap.startMs <= startMs && overlap.endMs < endMs) {
    return {
      side: 'left',
      visibleStartMs: overlap.endMs,
      visibleEndMs: endMs,
      hiddenStartMs: startMs,
      hiddenEndMs: overlap.endMs,
    }
  }
  // Right crop: sleep covers the end of the commitment.
  if (overlap.endMs >= endMs && overlap.startMs > startMs) {
    return {
      side: 'right',
      visibleStartMs: startMs,
      visibleEndMs: overlap.startMs,
      hiddenStartMs: overlap.startMs,
      hiddenEndMs: endMs,
    }
  }
  // Mid-split / fully covered projections are out of scope for v1.
  return null
}

function commitmentItem(record: CommitmentRecord): TimelineItem | null {
  if (!record.start_utc || !record.end_utc) return null
  const timeZone = record.timezone || 'UTC'
  const startMs = parseInstant(record.start_utc, timeZone)
  const endMs = parseInstant(record.end_utc, timeZone)
  if (startMs === null || endMs === null || endMs <= startMs) return null
  const timing: 'fixed' | 'flexible' = record.timing === 'fixed' ? 'fixed' : 'flexible'
  const visualState: VisualState = timing === 'fixed' ? 'fixed' : 'flexible'
  const title = asText(record.title) ?? '个人日程'

  let displayStartMs = startMs
  let displayEndMs = endMs
  let cropped: CropSide = 'none'
  let cropInfo: TimelineItem['cropInfo']
  if (timing === 'flexible' && record.original_start_utc && record.original_end_utc) {
    const originalStartMs = parseInstant(record.original_start_utc, timeZone)
    const originalEndMs = parseInstant(record.original_end_utc, timeZone)
    if (
      originalStartMs !== null &&
      originalEndMs !== null &&
      originalEndMs > originalStartMs &&
      (originalStartMs !== startMs || originalEndMs !== endMs)
    ) {
      displayStartMs = originalStartMs
      displayEndMs = originalEndMs
      if (startMs > originalStartMs) {
        cropped = 'left'
        cropInfo = {
          originalStartUtc: toIso(originalStartMs),
          originalEndUtc: toIso(originalEndMs),
          hiddenStartUtc: toIso(originalStartMs),
          hiddenEndUtc: toIso(startMs),
        }
      } else {
        cropped = 'right'
        cropInfo = {
          originalStartUtc: toIso(originalStartMs),
          originalEndUtc: toIso(originalEndMs),
          hiddenStartUtc: toIso(endMs),
          hiddenEndUtc: toIso(originalEndMs),
        }
      }
    }
  }

  return {
    id: record.id,
    eventId: record.commitment_id || record.id,
    category: 'commitment',
    rawKind: 'commitment',
    kindLabel: '个人日程',
    title,
    subtitle: '个人日程',
    startUtc: toIso(displayStartMs),
    endUtc: toIso(displayEndMs),
    visibleStartUtc: toIso(startMs),
    visibleEndUtc: toIso(endMs),
    durationMinutes: (endMs - startMs) / 60000,
    visualState,
    external: false,
    unlockable: true,
    locked: timing === 'fixed',
    cropped,
    cropInfo,
    source: 'commitment',
    timezone: timeZone,
  }
}

function sleepBlockItem(
  block: SleepBlockRecord,
  floatingSleepIds: Set<string> | null,
): TimelineItem | null {
  if (!block.start_utc || !block.end_utc) return null
  const startMs = parseInstant(block.start_utc, block.timezone || 'UTC')
  const endMs = parseInstant(block.end_utc, block.timezone || 'UTC')
  if (startMs === null || endMs === null || endMs <= startMs) return null
  const timing: 'fixed' | 'flexible' = block.timing === 'fixed' ? 'fixed' : 'flexible'
  const source = block.source ?? 'planned'
  const matchesFloating =
    floatingSleepIds === null ||
    [block.id, block.event_id, block.block_id].some(
      (candidate) => typeof candidate === 'string' && floatingSleepIds.has(candidate),
    )
  const quietFlexible =
    timing !== 'fixed' &&
    (source === 'baseline' || (floatingSleepIds !== null && !matchesFloating))
  const { visualState, unlockable, locked } = quietFlexible
    ? { visualState: 'baseline' as VisualState, unlockable: false, locked: false }
    : classifySleep(timing, source, false)
  const title =
    visualState === 'baseline' && source !== 'baseline'
      ? '睡眠安排'
      : sleepTitle(visualState, false)
  return {
    id: block.id,
    eventId: block.event_id || block.id,
    category: 'sleep',
    rawKind: 'sleep',
    kindLabel: '睡眠',
    title,
    subtitle: '计划睡眠',
    startUtc: toIso(startMs),
    endUtc: toIso(endMs),
    visibleStartUtc: toIso(startMs),
    visibleEndUtc: toIso(endMs),
    durationMinutes: (endMs - startMs) / 60000,
    visualState,
    external: false,
    unlockable,
    locked,
    cropped: 'none',
    source,
    timezone: block.timezone || 'UTC',
    role: block.role ?? 'main',
  }
}

function rawScheduleItem(event: TimelineEvent): TimelineItem | null {
  const payload = asRecord(event.payload)
  const startMs = parseInstant(event.occurred_at_utc, event.timezone || 'UTC')
  if (startMs === null) return null
  const endMs = rawScheduleEndMs(event, startMs)
  const effectiveEnd = endMs ?? startMs + 60_000
  const title = event.title
  let category: TimelineCategory = 'commitment'
  let rawKind: TimelineItem['rawKind'] = 'other'
  let kindLabel = '安排'
  let displayTitle = title || '安排'
  let external = false
  let visualState: VisualState = 'fixed'
  let unlockable = true

  if (title === 'duty' || title === 'flight') {
    category = 'duty'
    rawKind = title
    kindLabel = title === 'flight' ? '航班' : '执勤'
    const flightId = asText(payload.flight_id)
    displayTitle = title === 'flight' ? `航班 ${flightId ?? ''}`.trim() : '执勤'
    external = true
    visualState = 'fixed'
    unlockable = false
  } else if (title === 'commute') {
    category = 'commute'
    rawKind = 'commute'
    kindLabel = '通勤'
    displayTitle = payload.duty_boundary_estimated ? '通勤（执勤时间估算）' : '通勤'
    external = true
    visualState = 'fixed'
    unlockable = false
  } else {
    const timing = rawCommitmentTiming(payload)
    visualState = timing === 'fixed' ? 'fixed' : 'flexible'
    category = 'commitment'
    rawKind = 'commitment'
    kindLabel = '个人日程'
    const payloadTitle = asText(payload.title) ?? asText(payload.name) ?? asText(payload.label)
    displayTitle = payloadTitle ?? displayTitle
  }

  return {
    id: event.event_id,
    eventId: event.event_id,
    category,
    rawKind,
    kindLabel,
    title: displayTitle,
    subtitle: external ? '外部约束' : '个人日程',
    startUtc: toIso(startMs),
    endUtc: toIso(effectiveEnd),
    visibleStartUtc: toIso(startMs),
    visibleEndUtc: toIso(effectiveEnd),
    durationMinutes: (effectiveEnd - startMs) / 60000,
    visualState,
    external,
    unlockable,
    locked: visualState === 'fixed',
    cropped: 'none',
    source: event.source || 'timeline',
    timezone: event.timezone || 'UTC',
  }
}

function rawSleepItem(event: TimelineEvent): TimelineItem | null {
  const payload = asRecord(event.payload)
  const startMs = parseInstant(event.occurred_at_utc, event.timezone || 'UTC')
  if (startMs === null) return null
  const endMs = rawSleepEndMs(event)
  if (endMs === null || endMs <= startMs) return null
  const actual = event.realization === 'actual' || event.status === 'occurred'
  const timing = rawSleepTiming(payload)
  const source = event.source || 'planned'
  const { visualState, unlockable, locked } = classifySleep(timing, source, actual)
  const title = sleepTitle(visualState, actual)
  return {
    id: event.event_id,
    eventId: event.event_id,
    category: 'sleep',
    rawKind: 'sleep',
    kindLabel: actual ? '实际睡眠' : '睡眠',
    title,
    subtitle: actual ? '实际记录' : '计划睡眠',
    startUtc: toIso(startMs),
    endUtc: toIso(endMs),
    visibleStartUtc: toIso(startMs),
    visibleEndUtc: toIso(endMs),
    durationMinutes: (endMs - startMs) / 60000,
    visualState,
    external: false,
    unlockable,
    locked,
    cropped: 'none',
    source,
    timezone: event.timezone || 'UTC',
    role: asText(payload.role) ?? 'main',
    actual,
  }
}

export function buildTimelineItems({
  scheduleEvents,
  sleepEvents,
  state,
  floatingSleepIds = null,
}: BuildTimelineInput): TimelineItem[] {
  const items: TimelineItem[] = []
  const commitments = state?.commitments ?? []
  const sleepBlocks = state?.sleep_blocks ?? []
  const commitmentIds = new Set<string>()
  const sleepIds = new Set<string>()

  for (const record of commitments) {
    commitmentIds.add(record.id)
    if (record.commitment_id) commitmentIds.add(record.commitment_id)
    const item = commitmentItem(record)
    if (item) items.push(item)
  }

  for (const block of sleepBlocks) {
    sleepIds.add(block.id)
    if (block.event_id) sleepIds.add(block.event_id)
    if (block.block_id) sleepIds.add(block.block_id)
    const item = sleepBlockItem(block, floatingSleepIds)
    if (item) items.push(item)
  }

  for (const event of scheduleEvents) {
    if (event.retracted || event.superseded_by) continue
    if (commitmentIds.has(event.event_id)) continue
    const payload = asRecord(event.payload)
    const title = event.title
    const looksLikeCommitment =
      title === 'commitment' ||
      payload.kind === 'commitment' ||
      payload.commitment_id !== undefined ||
      'timing' in payload ||
      'locked' in payload
    if (title !== 'duty' && title !== 'flight' && title !== 'commute' && !looksLikeCommitment) {
      continue
    }
    const item = rawScheduleItem(event)
    if (item) items.push(item)
  }

  for (const event of sleepEvents) {
    if (event.retracted || event.superseded_by) continue
    if (sleepIds.has(event.event_id)) continue
    const isActual =
      event.realization === 'actual' || event.status === 'occurred'
    // When schedule state is present it is authoritative for planned sleep
    // rows; cached planned sleep events missing from it are stale/retracted.
    if (state && !isActual) continue
    const item = rawSleepItem(event)
    if (item) items.push(item)
  }

  // Single-side cropping applies only to flexible commitments blocked by
  // planned Sleep Blocks. Actual sleep history is never a planning blocker.
  const sleepIntervals: SleepInterval[] = items
    .filter((item) => item.category === 'sleep' && !item.actual)
    .map((item) => ({
      startMs: parseInstant(item.startUtc, item.timezone) ?? 0,
      endMs: parseInstant(item.endUtc, item.timezone) ?? 0,
    }))

  const resolved = items.map((item) => {
    if (item.category !== 'commitment' || item.visualState !== 'flexible') return item
    const startMs = parseInstant(item.startUtc, item.timezone)
    const endMs = parseInstant(item.endUtc, item.timezone)
    if (startMs === null || endMs === null) return item
    const crop = computeSingleSideCrop(startMs, endMs, sleepIntervals)
    if (!crop) return item
    return {
      ...item,
      visibleStartUtc: toIso(crop.visibleStartMs),
      visibleEndUtc: toIso(crop.visibleEndMs),
      durationMinutes: (crop.visibleEndMs - crop.visibleStartMs) / 60000,
      cropped: crop.side,
      cropInfo: {
        originalStartUtc: item.startUtc,
        originalEndUtc: item.endUtc,
        hiddenStartUtc: crop.hiddenStartMs === null ? null : toIso(crop.hiddenStartMs),
        hiddenEndUtc: crop.hiddenEndMs === null ? null : toIso(crop.hiddenEndMs),
      },
    }
  })

  return resolved.sort((a, b) => {
    const byStart = a.visibleStartUtc.localeCompare(b.visibleStartUtc)
    if (byStart !== 0) return byStart
    return a.id.localeCompare(b.id)
  })
}
