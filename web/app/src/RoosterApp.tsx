import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { AlertTriangle, Check, X } from 'lucide-react'
import {
  RoosterApiError,
  roosterApi,
  toBackendProfile,
  type RoosterApi,
} from './api/client'
import type {
  CommitmentMutationResult,
  CommitmentRecord,
  ImportResult,
  MutationMeta,
  PendingReplanSegment,
  PendingReplanSummary,
  ProposeCommitmentDiff,
  ProposeResult,
  RoosterProfile,
  RosterParseProgress,
  RosterParsingState,
  RosterPreview,
  ScheduleState,
  SleepBlockMutationResult,
  SleepBlockRecord,
  TimelineEvent,
} from './api/types'
import { AppMenuDrawer } from './components/AppMenuDrawer'
import { CalibratedTimeline } from './components/CalibratedTimeline'
import { DetailDrawer } from './components/DetailDrawer'
import { MobileHeader } from './components/MobileHeader'
import { RosterParsingStatus } from './components/RosterParsingStatus'
import { RosterPreviewModal } from './components/RosterPreviewModal'
import { ScheduleControlBar } from './components/ScheduleControlBar'
import { buildTimelineItems } from './timeline/buildTimelineItems'
import type { ActionOutcome, TimelineCategory, TimelineItem } from './types/schedule'
import {
  DAY_MS,
  HOUR_MS,
  TOTAL_HOURS,
  addDaysToDateString,
  formatHeaderDate,
  localDateString,
  zonedMidnightUtcMs,
  zonedTimeUtcMs,
} from './utils/time'

const PROFILE_KEY = 'rooster.app.profile.v1'
const PROFILE_CONFIRMED_KEY = 'rooster.app.profile-confirmed.v1'

const EMPTY_PROFILE: RoosterProfile = {
  userId: '',
  homeTimezone: '',
  homeport: '',
  commuteMinutes: null,
  preferredSleepStartHour: 23,
  sleepNeedHours: 8,
  habitWakeLocal: '07:00',
}

export interface RoosterAppProps {
  api?: RoosterApi
  initialProfile?: Partial<RoosterProfile>
  initialProfileConfirmed?: boolean
  initialFocusDate?: string
  now?: Date
}

interface HydratedTimeline {
  state: ScheduleState | null
  scheduleEvents: TimelineEvent[]
  sleepEvents: TimelineEvent[]
}

interface ToastState {
  message: string
  tone: 'success' | 'error'
}

function makeIdempotencyKey(action: string): string {
  const random =
    typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
      ? crypto.randomUUID()
      : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`
  return `${action}-${random}`
}

function applyMutationMeta(state: ScheduleState | null, response: MutationMeta): ScheduleState | null {
  if (!state) return state
  const next: ScheduleState = { ...state }
  if (typeof response.input_revision === 'number') {
    next.input_revision = response.input_revision
  }
  if (response.pending_replan) {
    next.pending_replan = response.pending_replan
  }
  if (Array.isArray(response.pending_replan_segments)) {
    next.pending_replan_segments = response.pending_replan_segments
    next.has_pending_replan = response.pending_replan
      ? Boolean(response.pending_replan.active)
      : response.pending_replan_segments.length > 0
  } else if (typeof response.replan_required === 'boolean') {
    next.has_pending_replan = response.replan_required
  }
  return next
}

function mergeCommitmentRecord(
  previous: CommitmentRecord | undefined,
  response: CommitmentMutationResult,
  item: TimelineItem,
): CommitmentRecord {
  const fallback: CommitmentRecord = previous ?? {
    id: response.id || item.id,
    commitment_id: response.commitment_id ?? response.id ?? item.eventId,
    title: response.title ?? item.title,
    kind: 'commitment',
    timing: response.timing ?? 'flexible',
    locked: response.locked ?? response.timing === 'fixed',
    flexible: response.flexible ?? response.timing !== 'fixed',
    start_utc: response.start_utc ?? item.startUtc,
    end_utc: response.end_utc ?? item.endUtc,
    duration_minutes: response.duration_minutes ?? item.durationMinutes,
    timezone: response.timezone ?? item.timezone,
  }
  const merged: CommitmentRecord = { ...fallback }
  if (response.id) merged.id = response.id
  if (response.commitment_id) merged.commitment_id = response.commitment_id
  if (response.title !== undefined) merged.title = response.title
  const timing =
    response.timing ??
    (typeof response.locked === 'boolean'
      ? response.locked
        ? 'fixed'
        : 'flexible'
      : merged.timing)
  merged.timing = timing
  merged.locked = response.locked ?? timing === 'fixed'
  merged.flexible = response.flexible ?? timing === 'flexible'
  if (response.start_utc) merged.start_utc = response.start_utc
  if (response.end_utc) merged.end_utc = response.end_utc
  if (typeof response.duration_minutes === 'number') {
    merged.duration_minutes = response.duration_minutes
  }
  if (response.timezone) merged.timezone = response.timezone
  return merged
}

function mergeSleepBlockRecord(
  previous: SleepBlockRecord | undefined,
  response: SleepBlockMutationResult,
  item: TimelineItem,
): SleepBlockRecord {
  const fallback: SleepBlockRecord = previous ?? {
    id: response.id || item.id,
    event_id: response.event_id ?? response.id ?? item.eventId,
    block_id: response.block_id ?? response.id ?? item.id,
    track: 'sleep',
    title: response.title ?? 'sleep',
    role: response.role ?? item.role ?? 'main',
    timing: response.timing ?? 'flexible',
    locked: response.locked ?? response.timing === 'fixed',
    flexible: response.flexible ?? response.timing !== 'fixed',
    pinned: response.pinned ?? false,
    start_utc: response.start_utc ?? item.startUtc,
    end_utc: response.end_utc ?? item.endUtc,
    duration_minutes: response.duration_minutes ?? item.durationMinutes,
    timezone: response.timezone ?? item.timezone,
    realization: response.realization ?? 'planned',
    source: response.source ?? item.source,
  }
  const merged: SleepBlockRecord = { ...fallback }
  if (response.id) merged.id = response.id
  if (response.event_id) merged.event_id = response.event_id
  if (response.block_id) merged.block_id = response.block_id
  if (response.title) merged.title = response.title
  if (response.role) merged.role = response.role
  const timing =
    response.timing ??
    (typeof response.locked === 'boolean'
      ? response.locked
        ? 'fixed'
        : 'flexible'
      : merged.timing)
  merged.timing = timing
  merged.locked = response.locked ?? timing === 'fixed'
  merged.flexible = response.flexible ?? timing === 'flexible'
  if (typeof response.pinned === 'boolean') {
    merged.pinned = response.pinned
  } else if (timing === 'fixed') {
    merged.pinned = true
  } else if (timing === 'flexible') {
    merged.pinned = false
  }
  if (response.start_utc) merged.start_utc = response.start_utc
  if (response.end_utc) merged.end_utc = response.end_utc
  if (typeof response.duration_minutes === 'number') {
    merged.duration_minutes = response.duration_minutes
  }
  if (response.timezone) merged.timezone = response.timezone
  if (response.realization) merged.realization = response.realization
  if (response.source !== undefined) merged.source = response.source
  return merged
}

function updateCommitmentHydration(
  hydrated: HydratedTimeline,
  item: TimelineItem,
  response: CommitmentMutationResult,
  mode: 'upsert' | 'remove',
): HydratedTimeline {
  const nextState = applyMutationMeta(hydrated.state, response)
  if (!nextState) return hydrated
  if (mode === 'remove') {
    return {
      state: {
        ...nextState,
        commitments: nextState.commitments.filter(
          (record) =>
            record.id !== item.id &&
            record.commitment_id !== item.id &&
            record.id !== item.eventId,
        ),
      },
      scheduleEvents: hydrated.scheduleEvents.filter(
        (event) => event.event_id !== item.id && event.event_id !== item.eventId,
      ),
      sleepEvents: hydrated.sleepEvents,
    }
  }
  const index = nextState.commitments.findIndex(
    (record) =>
      record.id === item.id ||
      record.commitment_id === item.id ||
      record.id === item.eventId ||
      record.commitment_id === item.eventId,
  )
  const previous = index >= 0 ? nextState.commitments[index] : undefined
  const merged = mergeCommitmentRecord(previous, response, item)
  const commitments =
    index >= 0
      ? nextState.commitments.map((record, i) => (i === index ? merged : record))
      : [...nextState.commitments, merged]
  return {
    ...hydrated,
    state: { ...nextState, commitments },
  }
}

function updateSleepHydration(
  hydrated: HydratedTimeline,
  item: TimelineItem,
  response: SleepBlockMutationResult,
  mode: 'upsert' | 'remove',
): HydratedTimeline {
  const nextState = applyMutationMeta(hydrated.state, response)
  if (!nextState) return hydrated
  if (mode === 'remove') {
    return {
      state: {
        ...nextState,
        sleep_blocks: nextState.sleep_blocks.filter(
          (block) =>
            block.id !== item.id &&
            block.event_id !== item.id &&
            block.block_id !== item.id &&
            block.id !== item.eventId &&
            block.event_id !== item.eventId,
        ),
      },
      scheduleEvents: hydrated.scheduleEvents,
      sleepEvents: hydrated.sleepEvents.filter(
        (event) => event.event_id !== item.id && event.event_id !== item.eventId,
      ),
    }
  }
  const index = nextState.sleep_blocks.findIndex(
    (block) =>
      block.id === item.id ||
      block.event_id === item.id ||
      block.block_id === item.id ||
      block.id === item.eventId ||
      block.event_id === item.eventId,
  )
  const previous = index >= 0 ? nextState.sleep_blocks[index] : undefined
  const merged = mergeSleepBlockRecord(previous, response, item)
  const sleepBlocks =
    index >= 0
      ? nextState.sleep_blocks.map((block, i) => (i === index ? merged : block))
      : [...nextState.sleep_blocks, merged]
  return {
    ...hydrated,
    state: { ...nextState, sleep_blocks: sleepBlocks },
  }
}

function describeConflictItem(conflict: Record<string, unknown>): string {
  const kind = typeof conflict.kind === 'string' ? conflict.kind : ''
  if (kind === 'duty') return '执勤'
  if (kind === 'commute') return '通勤'
  if (kind === 'flight') {
    return typeof conflict.flight_id === 'string' ? `航班 ${conflict.flight_id}` : '航班'
  }
  if (kind === 'fixed_commitment' || kind === 'existing_fixed_commitment') {
    return typeof conflict.title === 'string' && conflict.title
      ? `「${conflict.title}」`
      : '固定日程'
  }
  if (kind === 'sleep_block') return '睡眠安排'
  if (typeof conflict.title === 'string' && conflict.title) return conflict.title
  return '其它安排'
}

function errorDetail(error: RoosterApiError): Record<string, unknown> | undefined {
  if (!error.payload || typeof error.payload !== 'object') return undefined
  const payload = error.payload as Record<string, unknown>
  if (payload.detail && typeof payload.detail === 'object') {
    return payload.detail as Record<string, unknown>
  }
  return payload
}

function proposeFailureMessage(error: unknown): string {
  if (error instanceof RoosterApiError) {
    const detail = errorDetail(error)
    const code =
      (typeof detail?.error_code === 'string' ? detail.error_code : undefined) ?? error.code
    if (code === 'stale_input_revision' || /stale/i.test(error.message)) {
      return '输入版本已过期，已保留当前时间轴，请重试'
    }
    return error.message || '排程失败，请稍后重试'
  }
  return errorMessage(error, '排程失败，请稍后重试')
}

function replanFailureMessage(error: unknown): string {
  if (error instanceof RoosterApiError) {
    const detail = errorDetail(error)
    const code =
      (typeof detail?.error_code === 'string' ? detail.error_code : undefined) ?? error.code
    const reason = typeof detail?.reason_code === 'string' ? detail.reason_code : undefined
    const serverMessage =
      (typeof detail?.message === 'string' && detail.message) || error.message
    if (
      code === 'replan_infeasible' ||
      detail?.status === 'infeasible' ||
      detail?.failure_classification === 'infeasible'
    ) {
      const reasonText = reason && reason !== 'no_feasible_plan' ? `（${reason}）` : ''
      return `重排睡眠不可行${reasonText}：${serverMessage || '当前约束下无法生成可行睡眠方案'}。已保留待重排分段，可调整附近安排后重试。`
    }
    if (code === 'stale_input_revision' || /stale/i.test(error.message)) {
      return '输入版本已过期，已保留待重排分段，请刷新页面后重试。'
    }
    return `${serverMessage || '重排睡眠失败'}。已保留待重排分段，请稍后重试。`
  }
  return `${errorMessage(error, '重排睡眠失败')}。已保留待重排分段，请稍后重试。`
}

function commitmentFromDiff(diff: ProposeCommitmentDiff): CommitmentRecord {
  const timing: 'fixed' | 'flexible' =
    diff.timing === 'fixed' || diff.locked === true ? 'fixed' : 'flexible'
  return {
    id: diff.id,
    commitment_id: diff.commitment_id ?? diff.id,
    title: diff.title ?? '个人日程',
    kind: 'commitment',
    timing,
    locked: diff.locked ?? timing === 'fixed',
    flexible: diff.flexible ?? timing === 'flexible',
    start_utc:
      diff.start_utc ?? diff.effective_start_utc ?? diff.visible_start_utc ?? null,
    end_utc: diff.end_utc ?? diff.effective_end_utc ?? diff.visible_end_utc ?? null,
    duration_minutes:
      typeof diff.duration_minutes === 'number' ? diff.duration_minutes : undefined,
    timezone: diff.timezone ?? 'UTC',
    original_start_utc: diff.original_start_utc ?? null,
    original_end_utc: diff.original_end_utc ?? null,
    requested_start_utc: diff.requested_start_utc ?? null,
    requested_end_utc: diff.requested_end_utc ?? null,
    intrusion_status: diff.intrusion_status ?? null,
  }
}

function applyProposeResultToState(
  state: ScheduleState,
  response: ProposeResult,
): ScheduleState {
  const diffs =
    response.commitments ?? response.commitment_changes ?? response.commitment_diffs ?? []
  const byId = new Map(diffs.map((diff) => [diff.id, diff]))
  const deleted = new Set(
    diffs.filter((diff) => diff.action === 'delete').map((diff) => diff.id),
  )
  const commitments: CommitmentRecord[] = []
  for (const record of state.commitments) {
    if (deleted.has(record.id) || deleted.has(record.commitment_id)) continue
    const diff = byId.get(record.id) ?? byId.get(record.commitment_id)
    if (!diff || diff.action === 'delete') {
      commitments.push(record)
      continue
    }
    const next: CommitmentRecord = { ...record }
    const timing = diff.timing
    if (timing === 'fixed' || timing === 'flexible') next.timing = timing
    if (typeof diff.locked === 'boolean') next.locked = diff.locked
    if (typeof diff.flexible === 'boolean') next.flexible = diff.flexible
    if (diff.title) next.title = diff.title
    const visibleStart =
      diff.start_utc ?? diff.effective_start_utc ?? diff.visible_start_utc
    const visibleEnd = diff.end_utc ?? diff.effective_end_utc ?? diff.visible_end_utc
    if (visibleStart) next.start_utc = visibleStart
    if (visibleEnd) next.end_utc = visibleEnd
    if (typeof diff.duration_minutes === 'number') {
      next.duration_minutes = diff.duration_minutes
    }
    if (diff.timezone) next.timezone = diff.timezone
    if (diff.original_start_utc) next.original_start_utc = diff.original_start_utc
    if (diff.original_end_utc) next.original_end_utc = diff.original_end_utc
    if (diff.requested_start_utc) next.requested_start_utc = diff.requested_start_utc
    if (diff.requested_end_utc) next.requested_end_utc = diff.requested_end_utc
    if (diff.intrusion_status !== undefined) {
      next.intrusion_status = diff.intrusion_status
    }
    commitments.push(next)
  }
  for (const diff of diffs) {
    if (diff.action === 'delete') continue
    const exists = commitments.some(
      (record) =>
        record.id === diff.id ||
        record.commitment_id === diff.id ||
        record.id === diff.commitment_id ||
        (diff.commitment_id !== undefined && record.commitment_id === diff.commitment_id),
    )
    if (!exists) commitments.push(commitmentFromDiff(diff))
  }

  const sleepBlocks = [...state.sleep_blocks]
  const proposedSleepBlocks = Array.isArray(response.sleep_blocks)
    ? response.sleep_blocks
    : []
  for (const proposed of proposedSleepBlocks) {
    if (!proposed || !proposed.start_utc || !proposed.end_utc) continue
    const proposedIds = [proposed.id, proposed.event_id, proposed.block_id].filter(
      (value): value is string => typeof value === 'string' && value.length > 0,
    )
    const index = sleepBlocks.findIndex((block) =>
      [block.id, block.event_id, block.block_id].some(
        (value) => typeof value === 'string' && proposedIds.includes(value),
      ),
    )
    if (index >= 0) {
      const existing = sleepBlocks[index]
      const timing: 'fixed' | 'flexible' =
        proposed.timing === 'fixed' ? 'fixed' : 'flexible'
      sleepBlocks[index] = {
        ...existing,
        role: proposed.role ?? existing.role,
        timing,
        locked: proposed.locked ?? timing === 'fixed',
        flexible: proposed.flexible ?? timing === 'flexible',
        pinned:
          typeof proposed.pinned === 'boolean' ? proposed.pinned : existing.pinned,
        start_utc: proposed.start_utc,
        end_utc: proposed.end_utc,
        duration_minutes:
          typeof proposed.duration_minutes === 'number'
            ? proposed.duration_minutes
            : existing.duration_minutes,
      }
      continue
    }
    const fallbackId = proposed.block_id ?? proposed.id ?? `proposed-sleep-${sleepBlocks.length}`
    const timing: 'fixed' | 'flexible' =
      proposed.timing === 'fixed' ? 'fixed' : 'flexible'
    sleepBlocks.push({
      id: proposed.id ?? fallbackId,
      event_id: proposed.event_id ?? proposed.id ?? fallbackId,
      block_id: proposed.block_id ?? fallbackId,
      track: 'sleep',
      title: 'sleep',
      role: proposed.role ?? 'main',
      timing,
      locked: proposed.locked ?? timing === 'fixed',
      flexible: proposed.flexible ?? timing === 'flexible',
      pinned: Boolean(proposed.pinned),
      start_utc: proposed.start_utc,
      end_utc: proposed.end_utc,
      duration_minutes:
        typeof proposed.duration_minutes === 'number'
          ? proposed.duration_minutes
          : (Date.parse(proposed.end_utc) - Date.parse(proposed.start_utc)) / 60000,
      timezone: proposed.timezone ?? commitments[0]?.timezone ?? 'UTC',
      realization: 'planned',
      source: 'agent',
    })
  }

  return {
    ...state,
    input_revision:
      typeof response.input_revision === 'number'
        ? response.input_revision
        : state.input_revision,
    commitments,
    sleep_blocks: sleepBlocks,
  }
}

function summarizeSegments(segments: PendingReplanSegment[]): PendingReplanSummary {
  return {
    active: segments.length > 0,
    count: segments.length,
    segments,
    window_start_utc: segments[0]?.start_utc ?? null,
    window_end_utc: segments.length ? segments[segments.length - 1].end_utc : null,
  }
}

function classifyWriteError(
  error: unknown,
  fallback: string,
): { message: string; stale: boolean } {
  if (error instanceof RoosterApiError) {
    const payload =
      error.payload && typeof error.payload === 'object'
        ? (error.payload as Record<string, unknown>)
        : undefined
    const detail =
      payload && payload.detail && typeof payload.detail === 'object'
        ? (payload.detail as Record<string, unknown>)
        : payload
    const code =
      (typeof detail?.error_code === 'string' ? detail.error_code : undefined) ??
      error.code
    if (code === 'stale_input_revision' || /stale/i.test(error.message)) {
      return { message: '输入版本已过期，已刷新，请重试', stale: true }
    }
    const conflicts = detail && Array.isArray(detail.conflicts)
      ? (detail.conflicts as unknown[]).filter(
          (entry): entry is Record<string, unknown> =>
            Boolean(entry) && typeof entry === 'object',
        )
      : []
    if (conflicts.length > 0) {
      const names = [...new Set(conflicts.map(describeConflictItem))]
      return { message: `与${names.join('、')}冲突，已回弹`, stale: false }
    }
    if (error.status === 409) {
      return { message: `${error.message || '时间冲突'}，已回弹`, stale: false }
    }
    return { message: error.message || fallback, stale: false }
  }
  return { message: error instanceof Error ? error.message : fallback, stale: false }
}

function loadStoredProfile(): RoosterProfile {
  try {
    const raw = localStorage.getItem(PROFILE_KEY)
    if (!raw) return EMPTY_PROFILE
    const parsed: unknown = JSON.parse(raw)
    if (parsed && typeof parsed === 'object') {
      return { ...EMPTY_PROFILE, ...(parsed as Partial<RoosterProfile>) }
    }
  } catch {
    // ignore malformed local storage
  }
  return EMPTY_PROFILE
}

function loadStoredConfirmed(): boolean {
  try {
    return localStorage.getItem(PROFILE_CONFIRMED_KEY) === 'true'
  } catch {
    return false
  }
}

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message : fallback
}

export function RoosterApp({
  api = roosterApi,
  initialProfile,
  initialProfileConfirmed,
  initialFocusDate,
  now,
}: RoosterAppProps) {
  const [nowMs] = useState(() => (now ? now.getTime() : Date.now()))
  const [profile, setProfile] = useState<RoosterProfile>(() =>
    initialProfile ? { ...EMPTY_PROFILE, ...initialProfile } : loadStoredProfile(),
  )
  const [profileConfirmed, setProfileConfirmed] = useState<boolean>(() =>
    initialProfileConfirmed ?? (initialProfile ? false : loadStoredConfirmed()),
  )

  const initialTimeZone = profile.homeTimezone || 'UTC'
  const [focusDate] = useState(
    () => initialFocusDate ?? localDateString(nowMs, initialTimeZone),
  )
  const [visibleDay, setVisibleDay] = useState(focusDate)
  const [selectedCategory, setSelectedCategory] = useState<TimelineCategory | 'all'>('all')
  const [menuOpen, setMenuOpen] = useState(false)
  const [refreshKey, setRefreshKey] = useState(0)
  const [hydrated, setHydrated] = useState<HydratedTimeline>({
    state: null,
    scheduleEvents: [],
    sleepEvents: [],
  })
  const [timelineStatus, setTimelineStatus] = useState('')
  const [toast, setToast] = useState<ToastState | null>(null)
  const [detailItemId, setDetailItemId] = useState<string | null>(null)
  const [nlMessage, setNlMessage] = useState('')
  const [nlBusy, setNlBusy] = useState(false)
  const [nlError, setNlError] = useState<string | null>(null)
  const [replanBusy, setReplanBusy] = useState(false)
  const [replanError, setReplanError] = useState<string | null>(null)
  const [floatingSleepIds, setFloatingSleepIds] = useState<Set<string> | null>(null)
  const [rosterParsing, setRosterParsing] = useState<RosterParsingState | null>(null)
  const [rosterPreview, setRosterPreview] = useState<RosterPreview | null>(null)
  const [previewCoverageMonth, setPreviewCoverageMonth] = useState<string | null>(null)
  const [coverageMonth, setCoverageMonth] = useState(
    () => localDateString(nowMs, initialTimeZone).slice(0, 7),
  )
  const [isImporting, setIsImporting] = useState(false)
  const [importResult, setImportResult] = useState<ImportResult | null>(null)
  const [generatingBaseline, setGeneratingBaseline] = useState(false)
  const [jumpRequest, setJumpRequest] = useState(0)
  const fileInput = useRef<HTMLInputElement>(null)
  const toastTimer = useRef<number | null>(null)
  const hydrationRef = useRef(hydrated)
  hydrationRef.current = hydrated

  const userId = profile.userId.trim()
  const timeZone = profile.homeTimezone || 'UTC'
  const hasProfile =
    profileConfirmed &&
    !!userId &&
    !!profile.homeTimezone.trim() &&
    Number.isFinite(profile.preferredSleepStartHour) &&
    profile.sleepNeedHours > 0 &&
    !!profile.habitWakeLocal.trim()

  const originMs = useMemo(
    () => zonedMidnightUtcMs(addDaysToDateString(focusDate, -2), timeZone),
    [focusDate, timeZone],
  )
  const focusMs = useMemo(
    () => zonedTimeUtcMs(focusDate, 9, 0, timeZone),
    [focusDate, timeZone],
  )
  const fetchStartIso = useMemo(
    () => new Date(originMs - DAY_MS).toISOString(),
    [originMs],
  )
  const fetchEndIso = useMemo(
    () => new Date(originMs + TOTAL_HOURS * HOUR_MS + DAY_MS).toISOString(),
    [originMs],
  )

  const showToast = useCallback(
    (message: string, tone: 'success' | 'error' = 'success') => {
      setToast({ message, tone })
      if (toastTimer.current !== null) window.clearTimeout(toastTimer.current)
      toastTimer.current = window.setTimeout(() => setToast(null), 3500)
    },
    [],
  )

  const timelineItems = useMemo(
    () =>
      buildTimelineItems({
        scheduleEvents: hydrated.scheduleEvents,
        sleepEvents: hydrated.sleepEvents,
        state: hydrated.state,
        floatingSleepIds,
      }),
    [hydrated, floatingSleepIds],
  )

  const detailItem = useMemo(
    () => (detailItemId ? timelineItems.find((item) => item.id === detailItemId) ?? null : null),
    [detailItemId, timelineItems],
  )

  useEffect(() => {
    if (detailItemId && !detailItem) setDetailItemId(null)
  }, [detailItemId, detailItem])

  useEffect(
    () => () => {
      if (toastTimer.current !== null) window.clearTimeout(toastTimer.current)
    },
    [],
  )

  useEffect(() => {
    try {
      localStorage.setItem(PROFILE_KEY, JSON.stringify(profile))
    } catch {
      // ignore storage quota errors
    }
  }, [profile])

  useEffect(() => {
    try {
      localStorage.setItem(PROFILE_CONFIRMED_KEY, String(profileConfirmed))
    } catch {
      // ignore storage quota errors
    }
  }, [profileConfirmed])

  // Hydrate the live timeline from the real schedule state + schedule/sleep tracks.
  useEffect(() => {
    if (!userId) {
      setHydrated({ state: null, scheduleEvents: [], sleepEvents: [] })
      setTimelineStatus('请在设置中填写用户 ID')
      return
    }
    let live = true
    setTimelineStatus('正在读取时间轴…')
    Promise.all([
      api.getScheduleState(userId),
      api.listScheduleEvents(userId, fetchStartIso, fetchEndIso),
      api.listSleepEvents(userId, fetchStartIso, fetchEndIso),
    ])
      .then(([state, scheduleEvents, sleepEvents]) => {
        if (!live) return
        setHydrated({ state, scheduleEvents, sleepEvents })
        setTimelineStatus('')
      })
      .catch((error: unknown) => {
        if (!live) return
        setHydrated({ state: null, scheduleEvents: [], sleepEvents: [] })
        setTimelineStatus(`读取失败：${errorMessage(error, '无法连接后端')}`)
      })
    return () => {
      live = false
    }
  }, [api, userId, fetchStartIso, fetchEndIso, refreshKey])

  // Keep baseline sleep generated for the visible day once settings are confirmed.
  useEffect(() => {
    if (!hasProfile || !visibleDay) return
    let live = true
    api
      .generateBaseline(userId, visibleDay, toBackendProfile(profile))
      .then((result) => {
        if (live && result.created > 0) setRefreshKey((value) => value + 1)
      })
      .catch((error: unknown) => {
        if (live) {
          setTimelineStatus(`基线生成失败：${errorMessage(error, '无法连接后端')}`)
        }
      })
    return () => {
      live = false
    }
    // Only scheduling-relevant profile fields should retrigger baseline generation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    api,
    hasProfile,
    userId,
    visibleDay,
    profile.homeTimezone,
    profile.preferredSleepStartHour,
    profile.sleepNeedHours,
    profile.habitWakeLocal,
  ])

  const handleProfileChange = useCallback((patch: Partial<RoosterProfile>) => {
    setProfileConfirmed(false)
    setProfile((previous) => ({ ...previous, ...patch }))
  }, [])

  const handleConfirmProfile = async (confirmed: boolean) => {
    if (!confirmed) {
      setProfileConfirmed(false)
      return
    }
    const trimmedId = profile.userId.trim()
    const homeport = (profile.homeport ?? '').trim().toUpperCase()
    if (!trimmedId || !homeport) {
      showToast('请填写用户 ID 和基地机场')
      return
    }
    try {
      const result = await api.saveCommuteSettings(
        trimmedId,
        homeport,
        profile.commuteMinutes ?? null,
      )
      const updated: RoosterProfile = {
        ...profile,
        userId: trimmedId,
        homeport,
        homeTimezone: result.home_timezone,
      }
      setProfile(updated)
      setProfileConfirmed(true)
      setRefreshKey((value) => value + 1)
      if (result.missing_airports && result.missing_airports.length > 0) {
        showToast(`${result.missing_airports.length} 个航班缺少机场信息，无法生成通勤`)
      }
      await api.generateRosterMonth(
        trimmedId,
        visibleDay.slice(0, 7),
        toBackendProfile(updated),
      )
    } catch (error: unknown) {
      setProfileConfirmed(false)
      showToast(errorMessage(error, '设置保存失败'))
    }
  }

  const handleGenerateBaseline = async () => {
    if (!hasProfile) {
      showToast('请先填写并保存用户与睡眠作息')
      return
    }
    setGeneratingBaseline(true)
    try {
      const result = await api.generateBaseline(userId, visibleDay, toBackendProfile(profile))
      if (result.created > 0) {
        setRefreshKey((value) => value + 1)
        showToast(`已生成 ${result.created} 条基线睡眠`)
      } else {
        showToast('基线睡眠已是最新')
      }
    } catch (error: unknown) {
      showToast(errorMessage(error, '基线生成失败'))
    } finally {
      setGeneratingBaseline(false)
    }
  }

  const handleRosterFile = async (file?: File) => {
    if (!file) return
    setIsImporting(true)
    setRosterParsing({ filename: file.name, startedAt: Date.now(), stage: 'uploading' })
    try {
      const preview = await api.previewRoster(
        file,
        coverageMonth,
        profile.homeTimezone,
        (progress: RosterParseProgress) => {
          setRosterParsing((current) => (current ? { ...current, ...progress } : current))
        },
      )
      setRosterPreview(preview)
      setPreviewCoverageMonth(coverageMonth)
      setRosterParsing(null)
    } catch (error: unknown) {
      setRosterParsing((current) =>
        current
          ? {
              ...current,
              endedAt: Date.now(),
              error: errorMessage(error, '无法预览班表'),
            }
          : current,
      )
    } finally {
      setIsImporting(false)
    }
  }

  const confirmRoster = async () => {
    if (!rosterPreview) return
    const trimmedId = profile.userId.trim()
    if (!trimmedId) {
      showToast('请先在设置的用户与睡眠作息中填写用户 ID')
      return
    }
    if (!previewCoverageMonth || previewCoverageMonth !== coverageMonth) {
      showToast('月份已改变；请取消并重新解析，避免日期上下文不一致')
      return
    }
    setIsImporting(true)
    try {
      const result = await api.confirmRoster({
        userId: trimmedId,
        fileSha256: rosterPreview.fileSha256,
        coverageMonth: previewCoverageMonth,
        proposal: rosterPreview.proposal,
        profile: hasProfile ? toBackendProfile(profile) : null,
      })
      setImportResult(result)
      setRosterPreview(null)
      setRefreshKey((value) => value + 1)
      showToast(
        `班表确认已提交：录入 ${result.imported.length} 项，待核对 ${result.pending_items.length} 项`,
      )
    } catch (error: unknown) {
      showToast(errorMessage(error, '班表导入失败'))
    } finally {
      setIsImporting(false)
    }
  }

  const failWrite = useCallback(
    (error: unknown, fallback: string): ActionOutcome => {
      const { message, stale } = classifyWriteError(error, fallback)
      showToast(message, 'error')
      if (stale) setRefreshKey((value) => value + 1)
      return { ok: false }
    },
    [showToast],
  )

  const handleLockItem = useCallback(
    async (item: TimelineItem): Promise<ActionOutcome> => {
      const revision = hydrationRef.current.state?.input_revision ?? 0
      const isSleep = item.category === 'sleep'
      const key = makeIdempotencyKey(isSleep ? 'lock-sleep' : 'lock-commitment')
      try {
        if (isSleep) {
          const response = await api.lockSleepBlock(item.id, revision, key)
          setHydrated((previous) => updateSleepHydration(previous, item, response, 'upsert'))
        } else {
          const response = await api.lockCommitment(item.id, revision, key)
          setHydrated((previous) => updateCommitmentHydration(previous, item, response, 'upsert'))
        }
        showToast('已锁定并沉底')
        return { ok: true }
      } catch (error: unknown) {
        return failWrite(error, '锁定失败')
      }
    },
    [api, failWrite, showToast],
  )

  const handleUnlockItem = useCallback(
    async (item: TimelineItem): Promise<ActionOutcome> => {
      const revision = hydrationRef.current.state?.input_revision ?? 0
      const isSleep = item.category === 'sleep'
      const key = makeIdempotencyKey(isSleep ? 'unlock-sleep' : 'unlock-commitment')
      try {
        if (isSleep) {
          const response = await api.unlockSleepBlock(item.id, revision, key)
          setHydrated((previous) => updateSleepHydration(previous, item, response, 'upsert'))
          setFloatingSleepIds((previous) => {
            if (previous === null) return previous
            const next = new Set(previous)
            for (const identifier of [
              item.id,
              item.eventId,
              response.id,
              response.event_id,
              response.block_id,
            ]) {
              if (typeof identifier === 'string' && identifier) next.add(identifier)
            }
            return next
          })
        } else {
          const response = await api.unlockCommitment(item.id, revision, key)
          setHydrated((previous) => updateCommitmentHydration(previous, item, response, 'upsert'))
        }
        showToast('已解锁为可调整')
        return { ok: true }
      } catch (error: unknown) {
        return failWrite(error, '解锁失败')
      }
    },
    [api, failWrite, showToast],
  )

  const handleDeleteItem = useCallback(
    async (item: TimelineItem): Promise<ActionOutcome> => {
      const revision = hydrationRef.current.state?.input_revision ?? 0
      const isSleep = item.category === 'sleep'
      const key = makeIdempotencyKey(isSleep ? 'delete-sleep' : 'delete-commitment')
      try {
        if (isSleep) {
          const response = await api.deleteSleepBlock(item.id, revision, key)
          setHydrated((previous) => updateSleepHydration(previous, item, response, 'remove'))
        } else {
          const response = await api.deleteCommitment(item.id, revision, key)
          setHydrated((previous) => updateCommitmentHydration(previous, item, response, 'remove'))
        }
        showToast('已删除')
        return { ok: true }
      } catch (error: unknown) {
        return failWrite(error, '删除失败')
      }
    },
    [api, failWrite, showToast],
  )

  const handlePatchTime = useCallback(
    async (item: TimelineItem, startUtc: string, endUtc: string): Promise<ActionOutcome> => {
      if (item.category !== 'commitment') {
        showToast('睡眠时段暂不支持直接拖动，可锁定、解锁或删除', 'error')
        return { ok: false }
      }
      const revision = hydrationRef.current.state?.input_revision ?? 0
      const key = makeIdempotencyKey('patch-commitment')
      try {
        const response = await api.patchCommitment(
          item.id,
          { startUtc, endUtc },
          revision,
          key,
        )
        setHydrated((previous) => updateCommitmentHydration(previous, item, response, 'upsert'))
        showToast('时间已调整')
        return { ok: true }
      } catch (error: unknown) {
        return failWrite(error, '调整时间失败')
      }
    },
    [api, failWrite, showToast],
  )

  const handleToggleLock = useCallback(
    (item: TimelineItem): Promise<ActionOutcome> => {
      if (item.locked || item.visualState === 'fixed') {
        return handleUnlockItem(item)
      }
      return handleLockItem(item)
    },
    [handleLockItem, handleUnlockItem],
  )

  const handleSubmitNl = useCallback(async () => {
    const message = nlMessage.trim()
    if (!message || nlBusy || !userId) return
    const revision = hydrationRef.current.state?.input_revision ?? 0
    const idempotencyKey = makeIdempotencyKey('propose-schedule')
    setNlBusy(true)
    setNlError(null)
    try {
      const response = await api.proposeSchedule(
        userId,
        message,
        revision,
        idempotencyKey,
      )
      const [state, scheduleEvents, sleepEvents] = await Promise.all([
        api.getScheduleState(userId),
        api.listScheduleEvents(userId, fetchStartIso, fetchEndIso),
        api.listSleepEvents(userId, fetchStartIso, fetchEndIso),
      ])
      setHydrated({
        state: applyProposeResultToState(state, response),
        scheduleEvents,
        sleepEvents,
      })
      const changedSleepIds = response.changed_sleep_ids ?? []
      if (response.sleep_changes?.has_changes || changedSleepIds.length > 0) {
        setFloatingSleepIds(new Set(changedSleepIds))
      }
      setNlMessage('')
      const reply =
        response.assistant_message ?? response.reply ?? response.message ?? ''
      showToast(reply || '已更新日程')
    } catch (error: unknown) {
      const messageText = proposeFailureMessage(error)
      setNlError(messageText)
      showToast(messageText, 'error')
    } finally {
      setNlBusy(false)
    }
  }, [
    api,
    fetchEndIso,
    fetchStartIso,
    nlBusy,
    nlMessage,
    showToast,
    userId,
  ])

  const handleReplan = useCallback(async () => {
    const current = hydrationRef.current.state
    const segments = current?.pending_replan_segments ?? []
    if (!current || segments.length === 0 || replanBusy || !userId) return
    const windows = segments.map((segment) => ({
      window_start_utc: segment.start_utc,
      window_end_utc: segment.end_utc,
    }))
    const revision = current.input_revision
    const idempotencyKey = makeIdempotencyKey('replan-sleep')
    setReplanBusy(true)
    setReplanError(null)
    try {
      const response = await api.replanSchedule(
        userId,
        windows,
        revision,
        idempotencyKey,
      )
      setHydrated((previous) => {
        if (!previous.state) return previous
        const nextSegments =
          response.pending_replan_segments ?? previous.state.pending_replan_segments
        const nextSummary =
          response.pending_replan ??
          (response.pending_replan_segments
            ? summarizeSegments(nextSegments)
            : previous.state.pending_replan ?? summarizeSegments(nextSegments))
        const hasPending =
          typeof response.has_pending_replan === 'boolean'
            ? response.has_pending_replan
            : Boolean(nextSummary.active)
        let nextSleepBlocks = previous.state.sleep_blocks
        if (response.sleep_blocks) {
          nextSleepBlocks = response.sleep_blocks
        } else if (
          response.changed_sleep_blocks ||
          response.unchanged_sleep_blocks
        ) {
          const removed = new Set(response.removed_sleep_ids ?? [])
          const kept = previous.state.sleep_blocks.filter(
            (block) =>
              !removed.has(block.id) &&
              !removed.has(block.event_id) &&
              !removed.has(block.block_id),
          )
          nextSleepBlocks = [
            ...kept,
            ...(response.unchanged_sleep_blocks ?? []),
            ...(response.changed_sleep_blocks ?? []),
          ]
        }
        return {
          ...previous,
          state: {
            ...previous.state,
            input_revision:
              typeof response.input_revision === 'number'
                ? response.input_revision
                : previous.state.input_revision,
            pending_replan_segments: nextSegments,
            pending_replan: nextSummary,
            has_pending_replan: hasPending,
            sleep_blocks: nextSleepBlocks,
          },
        }
      })
      const changedIds = response.changed_sleep_ids ?? []
      setFloatingSleepIds(new Set(changedIds))
      showToast(
        changedIds.length > 0
          ? `已重排睡眠 · ${changedIds.length} 处变化`
          : '睡眠已重排',
      )
    } catch (error: unknown) {
      const messageText = replanFailureMessage(error)
      setReplanError(messageText)
      showToast(messageText, 'error')
    } finally {
      setReplanBusy(false)
    }
  }, [api, replanBusy, showToast, userId])

  const handleOpenDetail = useCallback((item: TimelineItem) => {
    setDetailItemId(item.id)
  }, [])

  const handleVisibleRangeChange = useCallback(
    (startMs: number) => {
      const day = localDateString(startMs, timeZone)
      setVisibleDay((previous) => (previous === day ? previous : day))
    },
    [timeZone],
  )

  const handleJumpToNow = () => {
    setJumpRequest((value) => value + 1)
  }

  const dateLabel = formatHeaderDate(nowMs, timeZone)
  const pendingSegments = hydrated.state?.pending_replan_segments ?? []

  return (
    <div
      data-testid="rooster-app"
      className="h-screen w-screen overflow-hidden bg-[#F8F7F4] text-[#1E2625] flex flex-col font-sans select-none"
    >
      <MobileHeader
        dateLabel={dateLabel}
        onOpenMenu={() => setMenuOpen(true)}
        onJumpToNow={handleJumpToNow}
      />

      {rosterParsing && (
        <RosterParsingStatus state={rosterParsing} onDismiss={() => setRosterParsing(null)} />
      )}

      <input
        ref={fileInput}
        type="file"
        data-testid="roster-file-input"
        accept="application/pdf,image/png,image/jpeg"
        className="hidden"
        onChange={(event) => {
          void handleRosterFile(event.target.files?.[0])
          event.currentTarget.value = ''
        }}
      />

      <div className="border-b border-neutral-200 bg-white text-xs text-neutral-600">
        <div className="mx-auto flex max-w-lg flex-wrap items-center gap-x-3 gap-y-1 py-2 pl-[64px] pr-3 sm:pl-[78px]">
          <span data-testid="visible-day">{visibleDay}</span>
          {hydrated.state && (
            <span data-testid="revision-indicator" className="font-mono-numbers">
              输入版本 {hydrated.state.input_revision}
            </span>
          )}
          {hydrated.state?.has_pending_replan && (
            <span
              data-testid="pending-replan-indicator"
              className="rounded-full bg-amber-50 px-2 py-0.5 font-medium text-amber-800"
            >
              待重排睡眠 · {pendingSegments.length} 段
            </span>
          )}
          {timelineStatus && (
            <span
              role="status"
              className={timelineStatus.startsWith('读取失败') ? 'text-rose-700' : 'text-neutral-500'}
            >
              {timelineStatus}
            </span>
          )}
        </div>
      </div>

      {importResult && (
        <details className="max-w-lg mx-auto w-full px-3 py-2 text-xs bg-emerald-50 border-b border-emerald-100">
          <summary className="cursor-pointer flex items-center justify-between">
            <span>
              导入结果：{importResult.imported.length} 项已保存 ·{' '}
              {importResult.pending_items.length} 项未导入待核对 ·{' '}
              {importResult.duplicates.length} 项重复 · {importResult.unresolved_items.length} 项未解析
            </span>
            <button
              type="button"
              onClick={(event) => {
                event.preventDefault()
                setImportResult(null)
              }}
              aria-label="关闭导入结果"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </summary>
          {importResult.pending_items.map((item) => (
            <p key={item.seq} className="mt-1 text-amber-900">
              项目 {item.seq + 1} 未导入：{item.reason} · {item.fields.join(', ')}
            </p>
          ))}
          {importResult.duplicates.map((item) => (
            <p key={item.seq} className="mt-1 text-neutral-600">
              项目 {item.seq + 1} 已存在（{item.event_id}）
            </p>
          ))}
          {importResult.unresolved_items.map((item, index) => (
            <p key={`${item.code}-${index}`} className="mt-1 text-amber-900">
              待核对：{item.message}
            </p>
          ))}
        </details>
      )}

      <main className="flex-1 min-h-0 w-full overflow-hidden relative">
        {userId ? (
          <CalibratedTimeline
            items={timelineItems}
            selectedCategory={selectedCategory}
            originMs={originMs}
            nowMs={nowMs}
            focusMs={focusMs}
            timeZone={timeZone}
            jumpRequest={jumpRequest}
            onVisibleRangeChange={handleVisibleRangeChange}
            onLockItem={handleLockItem}
            onDeleteItem={handleDeleteItem}
            onDragItem={handlePatchTime}
            onUnlockItem={handleUnlockItem}
            onOpenDetail={handleOpenDetail}
          />
        ) : (
          <div className="h-full w-full flex flex-col items-center justify-center gap-3 px-6 text-center">
            <div className="w-12 h-12 rounded-full bg-[#006564]/10 text-[#006564] flex items-center justify-center">
              <svg
                viewBox="0 0 24 24"
                fill="none"
                className="w-6 h-6"
                stroke="currentColor"
                strokeWidth="2"
                aria-hidden="true"
              >
                <path
                  d="M4 16C9 14 15 11 20 5C17 11 12 17 6 18C4 18 3 17 4 16Z"
                  fill="currentColor"
                  fillOpacity="0.2"
                />
                <path d="M4 16C9 14 15 11 20 5" strokeLinecap="round" />
              </svg>
            </div>
            <div>
              <p className="text-sm font-semibold text-[#006564]">开始你的排程与睡眠时间轴</p>
              <p className="mt-1 text-xs text-neutral-500">
                请在设置中填写用户 ID、基地机场与作息偏好，或导入班表。
              </p>
            </div>
            <button
              type="button"
              onClick={() => setMenuOpen(true)}
              className="min-h-10 rounded-xl bg-[#006564] px-4 py-2 text-sm text-white"
            >
              打开设置
            </button>
          </div>
        )}
      </main>

      {userId && (
        <ScheduleControlBar
          nlMessage={nlMessage}
          onNlMessageChange={setNlMessage}
          onSubmitNl={() => {
            void handleSubmitNl()
          }}
          nlBusy={nlBusy}
          nlError={nlError}
          pendingSegmentCount={pendingSegments.length}
          onReplan={() => {
            void handleReplan()
          }}
          replanBusy={replanBusy}
          replanError={replanError}
        />
      )}

      {rosterPreview && (
        <RosterPreviewModal
          preview={rosterPreview}
          coverageMonth={coverageMonth}
          previewCoverageMonth={previewCoverageMonth}
          onCoverageMonthChange={setCoverageMonth}
          profile={profile}
          onGoToSettings={() => {
            setRosterPreview(null)
            setMenuOpen(true)
          }}
          onCancel={() => setRosterPreview(null)}
          onConfirm={() => {
            void confirmRoster()
          }}
          importing={isImporting}
        />
      )}

      <AppMenuDrawer
        isOpen={menuOpen}
        onClose={() => setMenuOpen(false)}
        profile={profile}
        hasProfile={hasProfile}
        confirmed={profileConfirmed}
        onProfileChange={handleProfileChange}
        onConfirm={(confirmedValue) => {
          void handleConfirmProfile(confirmedValue)
        }}
        onImport={() => {
          setMenuOpen(false)
          window.setTimeout(() => fileInput.current?.click(), 0)
        }}
        importing={isImporting}
        onGenerateBaseline={() => {
          void handleGenerateBaseline()
        }}
        generatingBaseline={generatingBaseline}
        selectedCategory={selectedCategory}
        onSelectCategory={setSelectedCategory}
      />

      {detailItem && (
        <DetailDrawer
          item={detailItem}
          timeZone={timeZone}
          onClose={() => setDetailItemId(null)}
          onSaveTime={handlePatchTime}
          onToggleLock={handleToggleLock}
          onDelete={handleDeleteItem}
        />
      )}

      {toast && (
        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.18 }}
          role="status"
          data-testid="app-toast"
          data-tone={toast.tone}
          className={`fixed bottom-28 left-1/2 -translate-x-1/2 z-[70] glass-card-elevated px-4 py-2 rounded-full border text-xs font-medium flex items-center gap-2 shadow-xl whitespace-nowrap ${
            toast.tone === 'error'
              ? 'border-rose-300/60 text-rose-700'
              : 'border-[#006564]/30 text-[#006564]'
          }`}
        >
          {toast.tone === 'error' ? (
            <AlertTriangle className="w-3.5 h-3.5 text-rose-600" />
          ) : (
            <Check className="w-3.5 h-3.5 text-emerald-600" />
          )}
          <span>{toast.message}</span>
        </motion.div>
      )}
    </div>
  )
}

export default RoosterApp
