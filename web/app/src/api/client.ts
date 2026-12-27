import type {
  BackendProfilePayload,
  BaselineResult,
  CommitmentMutationResult,
  CommitmentPatch,
  CommuteSettingsResult,
  ConfirmRosterInput,
  ImportResult,
  ParsedRosterItem,
  ProposeResult,
  ReplanResult,
  ReplanWindow,
  RoosterProfile,
  RosterParseProgress,
  RosterPreview,
  RosterUnresolvedItem,
  RosterWarning,
  ScheduleState,
  SleepBlockMutationResult,
  TimelineEvent,
} from './types'

export type { RoosterProfile } from './types'

export class RoosterApiError extends Error {
  status: number
  code?: string
  payload?: unknown

  constructor(message: string, status: number, code?: string, payload?: unknown) {
    super(message)
    this.name = 'RoosterApiError'
    this.status = status
    this.code = code
    this.payload = payload
  }
}

export interface RoosterApi {
  getScheduleState(userId: string): Promise<ScheduleState>
  listScheduleEvents(userId: string, windowStart: string, windowEnd: string): Promise<TimelineEvent[]>
  listSleepEvents(userId: string, windowStart: string, windowEnd: string): Promise<TimelineEvent[]>
  saveCommuteSettings(
    userId: string,
    homeport: string,
    commuteMinutes: number | null,
  ): Promise<CommuteSettingsResult>
  generateBaseline(
    userId: string,
    startDate: string,
    profile: BackendProfilePayload,
  ): Promise<BaselineResult>
  generateRosterMonth(
    userId: string,
    month: string,
    profile: BackendProfilePayload,
  ): Promise<BaselineResult>
  previewRoster(
    file: File,
    coverageMonth: string,
    homeTimezone: string,
    onProgress?: (progress: RosterParseProgress) => void,
  ): Promise<RosterPreview>
  confirmRoster(input: ConfirmRosterInput): Promise<ImportResult>
  proposeSchedule(
    userId: string,
    message: string,
    inputRevision: number,
    idempotencyKey: string,
  ): Promise<ProposeResult>
  replanSchedule(
    userId: string,
    windows: ReplanWindow[],
    inputRevision: number,
    idempotencyKey: string,
  ): Promise<ReplanResult>
  lockCommitment(
    commitmentId: string,
    inputRevision: number,
    idempotencyKey: string,
  ): Promise<CommitmentMutationResult>
  unlockCommitment(
    commitmentId: string,
    inputRevision: number,
    idempotencyKey: string,
  ): Promise<CommitmentMutationResult>
  patchCommitment(
    commitmentId: string,
    patch: CommitmentPatch,
    inputRevision: number,
    idempotencyKey: string,
  ): Promise<CommitmentMutationResult>
  deleteCommitment(
    commitmentId: string,
    inputRevision: number,
    idempotencyKey: string,
  ): Promise<CommitmentMutationResult>
  lockSleepBlock(
    blockId: string,
    inputRevision: number,
    idempotencyKey: string,
  ): Promise<SleepBlockMutationResult>
  unlockSleepBlock(
    blockId: string,
    inputRevision: number,
    idempotencyKey: string,
  ): Promise<SleepBlockMutationResult>
  deleteSleepBlock(
    blockId: string,
    inputRevision: number,
    idempotencyKey: string,
  ): Promise<SleepBlockMutationResult>
}

interface RosterPreviewPayload {
  meta?: {
    file_sha256?: string
    file_sha256_hex?: string
    contract_version?: string
    model?: string
  }
  proposed_events?: ParsedRosterItem[]
  unresolved_items?: RosterUnresolvedItem[]
  warnings?: RosterWarning[]
}

const apiBase = (): string => (import.meta.env.VITE_ROOSTER_API_BASE ?? '').replace(/\/$/, '')

export function toBackendProfile(profile: RoosterProfile): BackendProfilePayload {
  return {
    home_timezone: profile.homeTimezone,
    preferred_sleep_start_hour: profile.preferredSleepStartHour,
    sleep_need_hours: profile.sleepNeedHours,
    habit_wake_local: profile.habitWakeLocal,
  }
}

function extractError(payload: unknown, status: number): { message: string; code?: string } {
  const record = payload && typeof payload === 'object' ? (payload as Record<string, unknown>) : null
  const detail = record?.detail
  let message: string | undefined
  let code: string | undefined
  if (typeof detail === 'string') {
    message = detail
  } else if (detail && typeof detail === 'object') {
    const detailRecord = detail as Record<string, unknown>
    if (typeof detailRecord.message === 'string') message = detailRecord.message
    if (typeof detailRecord.error_code === 'string') code = detailRecord.error_code
  }
  if (!message && typeof record?.message === 'string') message = record.message
  if (!code && typeof record?.error_code === 'string') code = record.error_code
  if (!code && typeof record?.error === 'string') code = record.error
  return { message: message ?? `请求失败 (${status})`, code }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  const response = await fetch(`${apiBase()}${path}`, { ...init, headers })
  const text = await response.text()
  let payload: unknown = null
  if (text) {
    try {
      payload = JSON.parse(text)
    } catch {
      if (response.ok) {
        throw new Error(`后端返回了无法解析的响应 (${response.status})`)
      }
    }
  }
  if (!response.ok) {
    const { message, code } = extractError(payload, response.status)
    throw new RoosterApiError(message, response.status, code, payload)
  }
  if (payload === null && response.status !== 204) {
    throw new Error(`后端返回空响应 (${response.status})`)
  }
  return payload as T
}

function mutationRequest<T>(
  path: string,
  method: 'POST' | 'PATCH' | 'DELETE',
  fields: Record<string, unknown>,
  inputRevision: number,
  idempotencyKey: string,
): Promise<T> {
  return request<T>(path, {
    method,
    headers: {
      'Idempotency-Key': idempotencyKey,
      'X-Input-Revision': String(inputRevision),
    },
    body: JSON.stringify({
      ...fields,
      input_revision: inputRevision,
      idempotency_key: idempotencyKey,
    }),
  })
}

async function previewRosterStream(
  file: File,
  coverageMonth: string,
  homeTimezone: string,
  onProgress?: (progress: RosterParseProgress) => void,
): Promise<RosterPreview> {
  const body = new FormData()
  body.append('file', file)
  const [year, month] = coverageMonth.split('-')
  if (year && month) {
    body.append('roster_year', year)
    body.append('roster_month', month)
  }
  if (homeTimezone) body.append('home_timezone', homeTimezone)
  onProgress?.({ stage: 'uploading' })
  const response = await fetch(`${apiBase()}/api/v1/roster/preview/stream`, {
    method: 'POST',
    body,
    headers: { Accept: 'text/event-stream' },
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    const { message } = extractError(payload, response.status)
    throw new Error(message)
  }
  if (!response.body) throw new Error('无法读取班表解析进度，请重试')
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let payload: RosterPreviewPayload | null = null
  try {
    while (!payload) {
      const { done, value } = await reader.read()
      buffer = (buffer + decoder.decode(value, { stream: !done })).replace(/\r\n/g, '\n')
      let boundary: number
      while ((boundary = buffer.indexOf('\n\n')) >= 0) {
        const frame = buffer.slice(0, boundary)
        buffer = buffer.slice(boundary + 2)
        const data = frame
          .split('\n')
          .filter((line) => line.startsWith('data:'))
          .map((line) => line.slice(5).trimStart())
          .join('\n')
        if (!data) continue
        const event = JSON.parse(data) as {
          type?: string
          stage?: string
          pages?: number
          message?: string
          result?: RosterPreviewPayload
        }
        if (event.type === 'error') throw new Error(event.message ?? '班表解析失败')
        if (
          event.type === 'progress' &&
          event.stage &&
          ['validating', 'rendering', 'recognizing', 'normalizing'].includes(event.stage)
        ) {
          onProgress?.({ stage: event.stage as RosterParseProgress['stage'], pages: event.pages })
        }
        if (event.type === 'complete') {
          payload = event.result ?? {}
          break
        }
      }
      if (done && !payload) throw new Error('解析连接中断，尚未收到完整结果。请重试。')
    }
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
  const meta = payload.meta
  return {
    previewId: typeof crypto !== 'undefined' && 'randomUUID' in crypto ? crypto.randomUUID() : `preview-${Date.now()}`,
    fileSha256: meta?.file_sha256 ?? meta?.file_sha256_hex ?? '',
    model: meta?.model,
    proposal: {
      contract_version: meta?.contract_version ?? 'roster-preview-v1',
      proposed_events: payload.proposed_events ?? [],
      unresolved_items: payload.unresolved_items ?? [],
      warnings: payload.warnings ?? [],
    },
  }
}

export const roosterApi: RoosterApi = {
  getScheduleState(userId) {
    return request<ScheduleState>(`/api/v1/schedule/state?${new URLSearchParams({ user_id: userId })}`)
  },

  listScheduleEvents(userId, windowStart, windowEnd) {
    const query = new URLSearchParams({
      user_id: userId,
      window_start: windowStart,
      window_end: windowEnd,
    })
    return request<TimelineEvent[]>(`/timeline/schedule/events?${query}`)
  },

  listSleepEvents(userId, windowStart, windowEnd) {
    const query = new URLSearchParams({
      user_id: userId,
      window_start: windowStart,
      window_end: windowEnd,
      include_end_utc: 'true',
    })
    return request<TimelineEvent[]>(`/timeline/sleep/events?${query}`)
  },

  saveCommuteSettings(userId, homeport, commuteMinutes) {
    return request<CommuteSettingsResult>('/api/v1/commute/settings', {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        homeport,
        commute_minutes: commuteMinutes,
      }),
    })
  },

  generateBaseline(userId, startDate, profile) {
    return request<BaselineResult>('/api/v1/baseline/generate', {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        start_date: startDate,
        profile,
      }),
    })
  },

  generateRosterMonth(userId, month, profile) {
    return request<BaselineResult>('/api/v1/baseline/roster-month', {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        month,
        profile,
      }),
    })
  },

  previewRoster(file, coverageMonth, homeTimezone, onProgress) {
    return previewRosterStream(file, coverageMonth, homeTimezone, onProgress)
  },

  confirmRoster(input) {
    return request<ImportResult>('/api/v1/roster/confirm', {
      method: 'POST',
      body: JSON.stringify({
        user_id: input.userId,
        file_sha256: input.fileSha256,
        coverage_month: input.coverageMonth,
        proposal: input.proposal,
        profile: input.profile,
      }),
    })
  },

  proposeSchedule(userId, message, inputRevision, idempotencyKey) {
    return mutationRequest<ProposeResult>(
      '/api/v1/schedule/propose',
      'POST',
      { user_id: userId, message },
      inputRevision,
      idempotencyKey,
    )
  },

  replanSchedule(userId, windows, inputRevision, idempotencyKey) {
    return mutationRequest<ReplanResult>(
      '/api/v1/schedule/replan',
      'POST',
      { user_id: userId, windows },
      inputRevision,
      idempotencyKey,
    )
  },

  lockCommitment(commitmentId, inputRevision, idempotencyKey) {
    return mutationRequest<CommitmentMutationResult>(
      `/api/v1/commitments/${encodeURIComponent(commitmentId)}/lock`,
      'POST',
      {},
      inputRevision,
      idempotencyKey,
    )
  },

  unlockCommitment(commitmentId, inputRevision, idempotencyKey) {
    return mutationRequest<CommitmentMutationResult>(
      `/api/v1/commitments/${encodeURIComponent(commitmentId)}/unlock`,
      'POST',
      {},
      inputRevision,
      idempotencyKey,
    )
  },

  patchCommitment(commitmentId, patch, inputRevision, idempotencyKey) {
    const body: Record<string, unknown> = {}
    if (patch.startUtc !== undefined) body.start_utc = patch.startUtc
    if (patch.endUtc !== undefined) body.end_utc = patch.endUtc
    if (patch.title !== undefined) body.title = patch.title
    return mutationRequest<CommitmentMutationResult>(
      `/api/v1/commitments/${encodeURIComponent(commitmentId)}`,
      'PATCH',
      body,
      inputRevision,
      idempotencyKey,
    )
  },

  deleteCommitment(commitmentId, inputRevision, idempotencyKey) {
    return mutationRequest<CommitmentMutationResult>(
      `/api/v1/commitments/${encodeURIComponent(commitmentId)}`,
      'DELETE',
      {},
      inputRevision,
      idempotencyKey,
    )
  },

  lockSleepBlock(blockId, inputRevision, idempotencyKey) {
    return mutationRequest<SleepBlockMutationResult>(
      `/api/v1/sleep/blocks/${encodeURIComponent(blockId)}/lock`,
      'POST',
      {},
      inputRevision,
      idempotencyKey,
    )
  },

  unlockSleepBlock(blockId, inputRevision, idempotencyKey) {
    return mutationRequest<SleepBlockMutationResult>(
      `/api/v1/sleep/blocks/${encodeURIComponent(blockId)}/unlock`,
      'POST',
      {},
      inputRevision,
      idempotencyKey,
    )
  },

  deleteSleepBlock(blockId, inputRevision, idempotencyKey) {
    return mutationRequest<SleepBlockMutationResult>(
      `/api/v1/sleep/blocks/${encodeURIComponent(blockId)}`,
      'DELETE',
      {},
      inputRevision,
      idempotencyKey,
    )
  },
}
