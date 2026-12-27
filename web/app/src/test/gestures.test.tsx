import { describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { RoosterApp } from '../RoosterApp'
import { RoosterApiError, type RoosterApi } from '../api/client'
import type {
  CommitmentMutationResult,
  CommitmentRecord,
  ImportResult,
  PendingReplanSegment,
  RoosterProfile,
  RosterParseProgress,
  RosterPreview,
  ScheduleState,
  SleepBlockMutationResult,
  SleepBlockRecord,
  TimelineEvent,
} from '../api/types'

const NOW = new Date('2026-06-02T09:00:00Z')
const FOCUS_DATE = '2026-06-02'

const profile: RoosterProfile = {
  userId: 'Eva',
  homeTimezone: 'UTC',
  homeport: 'HKG',
  commuteMinutes: 120,
  preferredSleepStartHour: 23,
  sleepNeedHours: 8,
  habitWakeLocal: '07:00',
}

const SEGMENT_1: PendingReplanSegment = {
  segment_id: 'seg-1',
  start_utc: '2026-06-02T15:00:00Z',
  end_utc: '2026-06-02T16:00:00Z',
  duration_minutes: 60,
  action: 'drag',
  actions: ['drag'],
  item_ids: ['c-flex'],
}

function pendingSummary(segments: PendingReplanSegment[]) {
  const sorted = [...segments].sort((a, b) => a.start_utc.localeCompare(b.start_utc))
  return {
    active: segments.length > 0,
    count: segments.length,
    segments,
    window_start_utc: sorted[0]?.start_utc ?? null,
    window_end_utc: sorted.length ? sorted[sorted.length - 1].end_utc : null,
  }
}

const fixedCommitment: CommitmentRecord = {
  id: 'c-fixed',
  commitment_id: 'c-fixed',
  title: '牙医预约',
  kind: 'commitment',
  timing: 'fixed',
  locked: true,
  flexible: false,
  start_utc: '2026-06-02T10:00:00Z',
  end_utc: '2026-06-02T11:00:00Z',
  duration_minutes: 60,
  timezone: 'UTC',
}

const flexibleCommitment: CommitmentRecord = {
  id: 'c-flex',
  commitment_id: 'c-flex',
  title: '健身',
  kind: 'commitment',
  timing: 'flexible',
  locked: false,
  flexible: true,
  start_utc: '2026-06-02T15:00:00Z',
  end_utc: '2026-06-02T16:00:00Z',
  duration_minutes: 60,
  timezone: 'UTC',
}

const baselineSleep: SleepBlockRecord = {
  id: 'sleep-base',
  event_id: 'sleep-base',
  block_id: 'base-1',
  track: 'sleep',
  title: 'sleep',
  role: 'main',
  timing: 'flexible',
  locked: false,
  flexible: true,
  start_utc: '2026-06-02T22:00:00Z',
  end_utc: '2026-06-03T06:00:00Z',
  duration_minutes: 480,
  timezone: 'UTC',
  realization: 'planned',
  source: 'baseline',
}

const lockedSleep: SleepBlockRecord = {
  id: 'sleep-locked',
  event_id: 'sleep-locked',
  block_id: 'locked-1',
  track: 'sleep',
  title: 'sleep',
  role: 'main',
  timing: 'fixed',
  locked: true,
  flexible: false,
  pinned: true,
  start_utc: '2026-06-03T22:00:00Z',
  end_utc: '2026-06-04T06:00:00Z',
  duration_minutes: 480,
  timezone: 'UTC',
  realization: 'planned',
  source: 'agent',
}

const dutyEvent: TimelineEvent = {
  event_id: 'duty-1',
  track: 'schedule',
  user_id: 'Eva',
  occurred_at_utc: '2026-06-02T18:00:00Z',
  timezone: 'UTC',
  source: 'system',
  status: 'planned',
  title: 'duty',
  payload: { end_utc: '2026-06-02T22:00:00Z' },
}

const commuteEvent: TimelineEvent = {
  event_id: 'commute-1',
  track: 'schedule',
  user_id: 'Eva',
  occurred_at_utc: '2026-06-02T16:00:00Z',
  timezone: 'UTC',
  source: 'system',
  status: 'planned',
  title: 'commute',
  payload: { end_utc: '2026-06-02T17:00:00Z' },
}

function baseState(overrides: Partial<ScheduleState> = {}): ScheduleState {
  return {
    user_id: 'Eva',
    input_revision: 7,
    pending_replan_segments: [],
    has_pending_replan: false,
    commitments: [fixedCommitment, flexibleCommitment],
    sleep_blocks: [baselineSleep, lockedSleep],
    ...overrides,
  }
}

function commitmentMutation(
  previous: CommitmentRecord,
  patch: Partial<CommitmentMutationResult>,
): CommitmentMutationResult {
  const record = { ...previous, ...patch }
  return {
    id: record.id,
    commitment_id: record.commitment_id,
    title: record.title,
    kind: record.kind,
    timing: record.timing,
    locked: record.locked,
    flexible: record.flexible,
    start_utc: record.start_utc,
    end_utc: record.end_utc,
    duration_minutes: record.duration_minutes,
    timezone: record.timezone,
    input_revision: 8,
    pending_replan_segments: [],
    pending_replan: pendingSummary([]),
    replan_required: false,
    ...patch,
  }
}

function sleepMutation(
  previous: SleepBlockRecord,
  patch: Partial<SleepBlockMutationResult>,
): SleepBlockMutationResult {
  const record = { ...previous, ...patch }
  return {
    id: record.id,
    event_id: record.event_id,
    block_id: record.block_id,
    track: 'sleep',
    title: record.title,
    role: record.role,
    timing: record.timing,
    locked: record.locked,
    flexible: record.flexible,
    pinned: record.pinned,
    start_utc: record.start_utc,
    end_utc: record.end_utc,
    duration_minutes: record.duration_minutes,
    timezone: record.timezone,
    realization: record.realization,
    source: record.source,
    input_revision: 8,
    pending_replan_segments: [],
    pending_replan: pendingSummary([]),
    replan_required: false,
    ...patch,
  }
}

function makeApi(overrides: Partial<RoosterApi> = {}): RoosterApi {
  const finding = (id: string): CommitmentRecord =>
    id === 'c-fixed' ? fixedCommitment : flexibleCommitment
  const sleepFinding = (id: string): SleepBlockRecord =>
    id === 'sleep-locked' ? lockedSleep : baselineSleep

  const base = {
    getScheduleState: vi.fn(async (_userId: string): Promise<ScheduleState> => baseState()),
    listScheduleEvents: vi.fn(
      async (_userId: string, _start: string, _end: string): Promise<TimelineEvent[]> => [
        dutyEvent,
        commuteEvent,
      ],
    ),
    listSleepEvents: vi.fn(
      async (_userId: string, _start: string, _end: string): Promise<TimelineEvent[]> => [],
    ),
    saveCommuteSettings: vi.fn(async () => ({
      home_timezone: 'UTC',
      status: 'generated',
      created: 0,
      removed: 0,
      missing_airports: [],
    })),
    generateBaseline: vi.fn(async () => ({ status: 'generated', created: 0 })),
    generateRosterMonth: vi.fn(async () => ({ status: 'generated', created: 0 })),
    previewRoster: vi.fn(
      async (
        _file: File,
        _coverageMonth: string,
        _homeTimezone: string,
        _onProgress?: (progress: RosterParseProgress) => void,
      ): Promise<RosterPreview> => ({
        previewId: 'preview-1',
        fileSha256: 'a'.repeat(64),
        proposal: {
          contract_version: 'roster-preview-v1',
          proposed_events: [],
          unresolved_items: [],
          warnings: [],
        },
      }),
    ),
    confirmRoster: vi.fn(async (): Promise<ImportResult> => ({
      import_id: 'import-1',
      coverage_month: '2026-06',
      imported: [],
      pending_items: [],
      duplicates: [],
      unresolved_items: [],
      blank_days: [],
    })),
    proposeSchedule: vi.fn(async () => ({
      status: 'committed',
      input_revision: 8,
      commitments: [],
    })),
    replanSchedule: vi.fn(async () => ({
      ok: true,
      status: 'replanned',
      input_revision: 8,
      changed_sleep_ids: [],
      sleep_blocks: [],
      pending_replan_segments: [],
    })),
    lockCommitment: vi.fn(async (id: string): Promise<CommitmentMutationResult> =>
      commitmentMutation(finding(id), {
        timing: 'fixed',
        locked: true,
        flexible: false,
        input_revision: 8,
      }),
    ),
    unlockCommitment: vi.fn(async (id: string): Promise<CommitmentMutationResult> =>
      commitmentMutation(finding(id), {
        timing: 'flexible',
        locked: false,
        flexible: true,
        input_revision: 8,
        pending_replan_segments: [SEGMENT_1],
        pending_replan: pendingSummary([SEGMENT_1]),
        replan_required: true,
      }),
    ),
    patchCommitment: vi.fn(
      async (
        id: string,
        patch: { startUtc?: string; endUtc?: string },
      ): Promise<CommitmentMutationResult> => {
        const previous = finding(id)
        return commitmentMutation(previous, {
          start_utc: patch.startUtc ?? previous.start_utc,
          end_utc: patch.endUtc ?? previous.end_utc,
          duration_minutes:
            patch.startUtc && patch.endUtc
              ? (Date.parse(patch.endUtc) - Date.parse(patch.startUtc)) / 60000
              : previous.duration_minutes,
          input_revision: 8,
          pending_replan_segments: [SEGMENT_1],
          pending_replan: pendingSummary([SEGMENT_1]),
          replan_required: true,
        })
      },
    ),
    deleteCommitment: vi.fn(async (id: string): Promise<CommitmentMutationResult> => ({
      ...commitmentMutation(finding(id), {
        input_revision: 8,
        pending_replan_segments: [SEGMENT_1],
        pending_replan: pendingSummary([SEGMENT_1]),
        replan_required: true,
      }),
      deleted: true,
    })),
    lockSleepBlock: vi.fn(async (id: string): Promise<SleepBlockMutationResult> =>
      sleepMutation(sleepFinding(id), {
        timing: 'fixed',
        locked: true,
        flexible: false,
        pinned: true,
        input_revision: 8,
      }),
    ),
    unlockSleepBlock: vi.fn(async (id: string): Promise<SleepBlockMutationResult> =>
      sleepMutation(sleepFinding(id), {
        timing: 'flexible',
        locked: false,
        flexible: true,
        pinned: false,
        input_revision: 8,
        pending_replan_segments: [SEGMENT_1],
        pending_replan: pendingSummary([SEGMENT_1]),
        replan_required: true,
      }),
    ),
    deleteSleepBlock: vi.fn(async (id: string): Promise<SleepBlockMutationResult> => ({
      ...sleepMutation(sleepFinding(id), {
        input_revision: 8,
        pending_replan_segments: [SEGMENT_1],
        pending_replan: pendingSummary([SEGMENT_1]),
        replan_required: true,
      }),
      deleted: true,
    })),
  } satisfies RoosterApi
  return { ...base, ...overrides }
}

function renderApp(api: RoosterApi) {
  return render(
    <RoosterApp
      api={api}
      initialProfile={profile}
      initialProfileConfirmed={false}
      initialFocusDate={FOCUS_DATE}
      now={NOW}
    />,
  )
}

function swipe(element: HTMLElement, dx: number, dy = 0, pointerId = 1) {
  const x = 220
  const y = 300
  fireEvent.pointerDown(element, { clientX: x, clientY: y, pointerId, pointerType: 'touch' })
  fireEvent.pointerMove(element, {
    clientX: x + dx,
    clientY: y + dy,
    pointerId,
    pointerType: 'touch',
  })
  fireEvent.pointerUp(element, {
    clientX: x + dx,
    clientY: y + dy,
    pointerId,
    pointerType: 'touch',
  })
}

function dragCard(handle: HTMLElement, dy: number, pointerId = 4) {
  const x = 200
  const y = 260
  fireEvent.pointerDown(handle, { clientX: x, clientY: y, pointerId, pointerType: 'touch' })
  fireEvent.pointerMove(handle, {
    clientX: x,
    clientY: y + dy,
    pointerId,
    pointerType: 'touch',
  })
  fireEvent.pointerUp(handle, {
    clientX: x,
    clientY: y + dy,
    pointerId,
    pointerType: 'touch',
  })
}

async function waitPastLongPress() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 360))
  })
}

function conflictError(kind: string, payload: Record<string, unknown>, code: string) {
  return new RoosterApiError(
    'conflict',
    409,
    code,
    {
      detail: {
        error_code: code,
        error: code.toUpperCase(),
        message: 'conflict',
        conflicts: [{ kind, ...payload }],
      },
    },
  )
}

describe('TinderSwipeCard right swipe lock', () => {
  it('locks a flexible card, sinks it into a fixed strip, and never queues a replan', async () => {
    const api = makeApi()
    renderApp(api)

    const card = await screen.findByTestId('flexible-card-c-flex')
    expect(card).toHaveStyle('touch-action: pan-y')

    swipe(card, 140)

    await waitFor(() => expect(api.lockCommitment).toHaveBeenCalledTimes(1))
    expect(api.lockCommitment).toHaveBeenCalledWith('c-flex', 7, expect.any(String))
    const key = vi.mocked(api.lockCommitment).mock.calls[0][2]
    expect(typeof key).toBe('string')
    expect(key.length).toBeGreaterThan(0)

    await waitFor(() => {
      expect(screen.getByTestId('timeline-strip-c-flex')).toHaveAttribute('data-state', 'fixed')
    })
    expect(screen.getByTestId('timeline-strip-c-flex')).toHaveAttribute('data-locked', 'true')
    expect(screen.queryByTestId('flexible-card-c-flex')).not.toBeInTheDocument()
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 8')
    expect(screen.queryByTestId('pending-replan-indicator')).not.toBeInTheDocument()
  })

  it('snaps back and toasts the conflicting block on 409 conflict', async () => {
    const api = makeApi()
    vi.mocked(api.lockCommitment).mockRejectedValueOnce(
      conflictError(
        'fixed_commitment',
        { id: 'c-fixed', commitment_id: 'c-fixed', title: '牙医预约' },
        'commitment_conflict',
      ),
    )
    renderApp(api)

    const card = await screen.findByTestId('flexible-card-c-flex')
    swipe(card, 140)

    await waitFor(() => expect(api.lockCommitment).toHaveBeenCalledTimes(1))
    await waitFor(() => {
      expect(screen.getByTestId('app-toast')).toHaveTextContent('牙医预约')
    })
    await waitFor(() => {
      expect(screen.getByTestId('flexible-card-c-flex')).toHaveAttribute(
        'data-flying-out',
        'false',
      )
    })
    const strip = screen.getByTestId('timeline-strip-c-flex')
    expect(strip).toHaveAttribute('data-state', 'flexible')
    expect(strip).toHaveAttribute('data-locked', 'false')
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 7')
  })

  it('snaps back and refreshes when the server reports a stale input_revision', async () => {
    const api = makeApi()
    vi.mocked(api.lockCommitment).mockRejectedValueOnce(
      new RoosterApiError('stale input revision', 409, 'stale_input_revision', {
        detail: {
          error_code: 'stale_input_revision',
          error: 'STALE_INPUT_REVISION',
          message: 'input_revision is stale',
        },
      }),
    )
    renderApp(api)

    const card = await screen.findByTestId('flexible-card-c-flex')
    swipe(card, 140)

    await waitFor(() => expect(screen.getByTestId('app-toast')).toHaveTextContent('过期'))
    await waitFor(() =>
      expect(vi.mocked(api.getScheduleState).mock.calls.length).toBeGreaterThanOrEqual(2),
    )
    await waitFor(() => {
      expect(screen.getByTestId('flexible-card-c-flex')).toBeInTheDocument()
    })
    expect(screen.getByTestId('timeline-strip-c-flex')).toHaveAttribute('data-state', 'flexible')
  })
})

describe('TinderSwipeCard left swipe delete', () => {
  it('deletes on the server, leaves a gap, and records pending replan segments', async () => {
    const api = makeApi()
    renderApp(api)

    const card = await screen.findByTestId('flexible-card-c-flex')
    swipe(card, -140)

    await waitFor(() => expect(api.deleteCommitment).toHaveBeenCalledTimes(1))
    expect(api.deleteCommitment).toHaveBeenCalledWith('c-flex', 7, expect.any(String))
    expect(api.lockCommitment).not.toHaveBeenCalled()

    await waitFor(() => {
      expect(screen.queryByTestId('flexible-card-c-flex')).not.toBeInTheDocument()
    })
    expect(screen.queryByTestId('timeline-strip-c-flex')).not.toBeInTheDocument()
    expect(screen.getByTestId('pending-replan-indicator')).toHaveTextContent('1 段')
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 8')
  })

  it('snaps back without deleting when the delete returns 409', async () => {
    const api = makeApi()
    vi.mocked(api.deleteCommitment).mockRejectedValueOnce(
      conflictError('duty', { id: 'duty-1' }, 'commitment_conflict'),
    )
    renderApp(api)

    const card = await screen.findByTestId('flexible-card-c-flex')
    swipe(card, -140)

    await waitFor(() => expect(screen.getByTestId('app-toast')).toHaveTextContent('执勤'))
    expect(screen.getByTestId('timeline-strip-c-flex')).toHaveAttribute('data-state', 'flexible')
    expect(screen.getByTestId('flexible-card-c-flex')).toBeInTheDocument()
  })
})

describe('TinderSwipeCard vertical drag', () => {
  it('patches time via the dedicated drag handle while keeping Flexible authority', async () => {
    const api = makeApi()
    renderApp(api)

    await screen.findByTestId('flexible-card-c-flex')
    const handle = screen.getByTestId('card-drag-handle-c-flex')
    expect(handle).toHaveStyle('touch-action: none')

    dragCard(handle, 40)

    await waitFor(() => expect(api.patchCommitment).toHaveBeenCalledTimes(1))
    expect(api.patchCommitment).toHaveBeenCalledWith(
      'c-flex',
      {
        startUtc: '2026-06-02T15:30:00.000Z',
        endUtc: '2026-06-02T16:30:00.000Z',
      },
      7,
      expect.any(String),
    )
    expect(api.lockCommitment).not.toHaveBeenCalled()
    expect(api.unlockCommitment).not.toHaveBeenCalled()

    await waitFor(() => {
      expect(screen.getByTestId('timeline-strip-c-flex')).toHaveAttribute('data-state', 'flexible')
    })
    const updatedCard = screen.getByTestId('flexible-card-c-flex')
    expect(updatedCard).toHaveTextContent('15:30')
    expect(updatedCard).toHaveTextContent('16:30')
    expect(screen.getByTestId('pending-replan-indicator')).toHaveTextContent('1 段')
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 8')
  })

  it('snaps back to original time and names the conflicting block on 409', async () => {
    const api = makeApi()
    vi.mocked(api.patchCommitment).mockRejectedValueOnce(
      conflictError(
        'duty',
        { id: 'duty-1', start_utc: '2026-06-02T18:00:00Z', end_utc: '2026-06-02T22:00:00Z' },
        'commitment_conflict',
      ),
    )
    renderApp(api)

    await screen.findByTestId('flexible-card-c-flex')
    dragCard(screen.getByTestId('card-drag-handle-c-flex'), 60)

    await waitFor(() => expect(api.patchCommitment).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(screen.getByTestId('app-toast')).toHaveTextContent('执勤'))
    await waitFor(() => {
      expect(screen.getByTestId('flexible-card-c-flex')).toHaveAttribute('data-dragging', 'false')
    })
    const snapped = screen.getByTestId('flexible-card-c-flex')
    expect(snapped).toHaveTextContent('15:00')
    expect(snapped).toHaveTextContent('16:00')
    expect(screen.getByTestId('timeline-strip-c-flex')).toHaveAttribute('data-state', 'flexible')
    expect(screen.queryByTestId('pending-replan-indicator')).not.toBeInTheDocument()
  })

  it('ignores a zero-shift drag release without writing', async () => {
    const api = makeApi()
    renderApp(api)

    await screen.findByTestId('flexible-card-c-flex')
    dragCard(screen.getByTestId('card-drag-handle-c-flex'), 0)

    await act(async () => {
      await Promise.resolve()
    })
    expect(api.patchCommitment).not.toHaveBeenCalled()
    expect(api.lockCommitment).not.toHaveBeenCalled()
  })
})

describe('gesture cancellation and axis locking', () => {
  it('performs zero API writes and snaps back on pointercancel during a card swipe', async () => {
    const api = makeApi()
    renderApp(api)

    const card = await screen.findByTestId('flexible-card-c-flex')
    fireEvent.pointerDown(card, { clientX: 200, clientY: 300, pointerId: 8 })
    fireEvent.pointerMove(card, { clientX: 360, clientY: 300, pointerId: 8 })
    expect(card).toHaveAttribute('data-swiping', 'true')
    fireEvent.pointerCancel(card, { clientX: 360, clientY: 300, pointerId: 8 })

    await act(async () => {
      await Promise.resolve()
    })
    expect(api.lockCommitment).not.toHaveBeenCalled()
    expect(api.deleteCommitment).not.toHaveBeenCalled()
    expect(api.patchCommitment).not.toHaveBeenCalled()
    expect(api.unlockCommitment).not.toHaveBeenCalled()
    expect(card).toHaveAttribute('data-swiping', 'false')
    expect(card).toHaveAttribute('data-flying-out', 'false')
    expect(screen.getByTestId('timeline-strip-c-flex')).toHaveAttribute('data-state', 'flexible')
  })

  it('performs zero API writes and snaps back on pointercancel during a drag', async () => {
    const api = makeApi()
    renderApp(api)

    const card = await screen.findByTestId('flexible-card-c-flex')
    const handle = screen.getByTestId('card-drag-handle-c-flex')
    fireEvent.pointerDown(handle, { clientX: 200, clientY: 220, pointerId: 9 })
    fireEvent.pointerMove(handle, { clientX: 200, clientY: 280, pointerId: 9 })
    expect(card).toHaveTextContent('15:45')
    fireEvent.pointerCancel(handle, { clientX: 200, clientY: 280, pointerId: 9 })

    await act(async () => {
      await Promise.resolve()
    })
    expect(api.patchCommitment).not.toHaveBeenCalled()
    expect(api.lockCommitment).not.toHaveBeenCalled()
    expect(card).toHaveTextContent('15:00')
    expect(card).toHaveTextContent('16:00')
    expect(card).toHaveAttribute('data-dragging', 'false')
  })

  it('locks vertical timeline movement to scroll so it never triggers a swipe', async () => {
    const api = makeApi()
    renderApp(api)

    const card = await screen.findByTestId('flexible-card-c-flex')
    swipe(card, 12, 90)

    await act(async () => {
      await Promise.resolve()
    })
    expect(api.lockCommitment).not.toHaveBeenCalled()
    expect(api.deleteCommitment).not.toHaveBeenCalled()
    expect(api.patchCommitment).not.toHaveBeenCalled()
    expect(card).toHaveAttribute('data-swiping', 'false')
    expect(screen.getByTestId('timeline-strip-c-flex')).toHaveAttribute('data-state', 'flexible')
  })
})

describe('long-press unlock on settled Fixed strips', () => {
  it('long-pressing a Fixed commitment unlocks it into a floating card after haptic feedback', async () => {
    const vibrate = vi.fn()
    Object.defineProperty(window.navigator, 'vibrate', {
      value: vibrate,
      configurable: true,
    })
    const api = makeApi()
    renderApp(api)

    const strip = await screen.findByTestId('timeline-strip-c-fixed')
    fireEvent.pointerDown(strip, { clientX: 50, clientY: 50, pointerId: 2 })
    await waitPastLongPress()

    await waitFor(() => expect(api.unlockCommitment).toHaveBeenCalledTimes(1))
    expect(api.unlockCommitment).toHaveBeenCalledWith('c-fixed', 7, expect.any(String))
    expect(vibrate).toHaveBeenCalled()

    fireEvent.pointerUp(strip, { clientX: 50, clientY: 50, pointerId: 2 })
    fireEvent.click(strip)

    await waitFor(() => {
      expect(screen.getByTestId('flexible-card-c-fixed')).toBeInTheDocument()
    })
    expect(screen.getByTestId('timeline-strip-c-fixed')).toHaveAttribute('data-state', 'flexible')
    expect(screen.getByTestId('timeline-strip-c-fixed')).toHaveAttribute('data-locked', 'false')
    expect(screen.queryByTestId('detail-drawer')).not.toBeInTheDocument()
    expect(screen.getByTestId('pending-replan-indicator')).toHaveTextContent('1 段')
  })

  it('long-pressing a locked Sleep Block unlocks it without restoring cropped duration', async () => {
    const vibrate = vi.fn()
    Object.defineProperty(window.navigator, 'vibrate', {
      value: vibrate,
      configurable: true,
    })
    const api = makeApi()
    vi.mocked(api.unlockSleepBlock).mockResolvedValueOnce(
      sleepMutation(lockedSleep, {
        timing: 'flexible',
        locked: false,
        flexible: true,
        pinned: false,
        input_revision: 8,
        pending_replan_segments: [SEGMENT_1],
        pending_replan: pendingSummary([SEGMENT_1]),
        replan_required: true,
      }),
    )
    renderApp(api)

    const strip = await screen.findByTestId('timeline-strip-sleep-locked')
    fireEvent.pointerDown(strip, { clientX: 50, clientY: 500, pointerId: 3 })
    await waitPastLongPress()

    await waitFor(() => expect(api.unlockSleepBlock).toHaveBeenCalledTimes(1))
    expect(api.unlockSleepBlock).toHaveBeenCalledWith('sleep-locked', 7, expect.any(String))
    expect(vibrate).toHaveBeenCalled()
    fireEvent.pointerUp(strip, { clientX: 50, clientY: 500, pointerId: 3 })

    await waitFor(() => {
      expect(screen.getByTestId('flexible-card-sleep-locked')).toBeInTheDocument()
    })
    const card = screen.getByTestId('flexible-card-sleep-locked')
    expect(card).toHaveTextContent('22:00')
    expect(card).toHaveTextContent('06:00')
    expect(screen.getByTestId('timeline-strip-sleep-locked')).toHaveAttribute(
      'data-state',
      'flexible',
    )
  })

  it('ignores long-press on Duty and Commute strips and never floats them', async () => {
    const api = makeApi()
    renderApp(api)

    const duty = await screen.findByTestId('timeline-strip-duty-1')
    const commute = screen.getByTestId('timeline-strip-commute-1')

    for (const [strip, id] of [
      [duty, 'duty-1'],
      [commute, 'commute-1'],
    ] as const) {
      fireEvent.pointerDown(strip, { clientX: 30, clientY: 100, pointerId: 6 })
      await waitPastLongPress()
      fireEvent.pointerUp(strip, { clientX: 30, clientY: 100, pointerId: 6 })
      fireEvent.click(strip)
      expect(api.unlockCommitment).not.toHaveBeenCalled()
      expect(api.unlockSleepBlock).not.toHaveBeenCalled()
      expect(screen.queryByTestId(`flexible-card-${id}`)).not.toBeInTheDocument()
      expect(strip).toHaveAttribute('data-state', 'fixed')
      const drawer = screen.getByTestId('detail-drawer')
      expect(drawer).toHaveTextContent('只读')
      expect(within(drawer).queryByRole('button', { name: /解锁|锁定|删除|保存时间/ })).toBeNull()
      expect(within(drawer).queryByRole('textbox')).toBeNull()
      fireEvent.click(within(drawer).getByRole('button', { name: '关闭详情' }))
    }
  })

  it('a quick tap on a Fixed strip opens the drawer instead of unlocking', async () => {
    const user = userEvent.setup()
    const api = makeApi()
    renderApp(api)

    const strip = await screen.findByTestId('timeline-strip-c-fixed')
    await user.click(strip)

    expect(screen.getByTestId('detail-drawer')).toBeInTheDocument()
    expect(api.unlockCommitment).not.toHaveBeenCalled()
  })

  it('cancels a pending long press on pointercancel with zero writes', async () => {
    const api = makeApi()
    renderApp(api)

    const strip = await screen.findByTestId('timeline-strip-c-fixed')
    fireEvent.pointerDown(strip, { clientX: 50, clientY: 50, pointerId: 11 })
    fireEvent.pointerCancel(strip, { clientX: 50, clientY: 50, pointerId: 11 })
    await waitPastLongPress()

    expect(api.unlockCommitment).not.toHaveBeenCalled()
    expect(api.lockCommitment).not.toHaveBeenCalled()
    expect(api.unlockSleepBlock).not.toHaveBeenCalled()
    expect(screen.getByTestId('timeline-strip-c-fixed')).toHaveAttribute('data-state', 'fixed')
    expect(screen.queryByTestId('flexible-card-c-fixed')).not.toBeInTheDocument()

    // The cancelled pointer does not fire a stray drawer tap, and the next tap still works.
    fireEvent.click(strip)
    expect(screen.queryByTestId('detail-drawer')).not.toBeInTheDocument()
    fireEvent.click(strip)
    expect(screen.getByTestId('detail-drawer')).toBeInTheDocument()
  })
})

describe('bottom detail/action drawer', () => {
  it('edits commitment start/end times, unlocks, and deletes with fresh revision and unique keys', async () => {
    const user = userEvent.setup()
    const api = makeApi()
    vi.mocked(api.patchCommitment).mockResolvedValueOnce(
      commitmentMutation(fixedCommitment, {
        start_utc: '2026-06-02T10:00:00.000Z',
        end_utc: '2026-06-02T11:30:00.000Z',
        duration_minutes: 90,
        timing: 'fixed',
        locked: true,
        flexible: false,
        input_revision: 8,
        pending_replan_segments: [SEGMENT_1],
        pending_replan: pendingSummary([SEGMENT_1]),
        replan_required: true,
      }),
    )
    vi.mocked(api.unlockCommitment).mockResolvedValueOnce(
      commitmentMutation(fixedCommitment, {
        timing: 'flexible',
        locked: false,
        flexible: true,
        input_revision: 9,
        pending_replan_segments: [SEGMENT_1],
        pending_replan: pendingSummary([SEGMENT_1]),
        replan_required: true,
      }),
    )
    vi.mocked(api.deleteCommitment).mockResolvedValueOnce({
      ...commitmentMutation(fixedCommitment, {
        timing: 'flexible',
        locked: false,
        flexible: true,
        input_revision: 10,
        pending_replan_segments: [SEGMENT_1],
        pending_replan: pendingSummary([SEGMENT_1]),
        replan_required: true,
      }),
      deleted: true,
    })
    renderApp(api)

    const strip = await screen.findByTestId('timeline-strip-c-fixed')
    await user.click(strip)
    const drawer = screen.getByTestId('detail-drawer')
    expect(within(drawer).getByText('牙医预约')).toBeInTheDocument()
    const startInput = within(drawer).getByLabelText('开始时间') as HTMLInputElement
    const endInput = within(drawer).getByLabelText('结束时间') as HTMLInputElement
    expect(startInput.value).toBe('2026-06-02T10:00')
    expect(endInput.value).toBe('2026-06-02T11:00')

    fireEvent.change(endInput, { target: { value: '2026-06-02T11:30' } })
    await user.click(within(drawer).getByRole('button', { name: '保存时间' }))

    await waitFor(() => expect(api.patchCommitment).toHaveBeenCalledTimes(1))
    expect(api.patchCommitment).toHaveBeenCalledWith(
      'c-fixed',
      {
        startUtc: '2026-06-02T10:00:00.000Z',
        endUtc: '2026-06-02T11:30:00.000Z',
      },
      7,
      expect.any(String),
    )
    await waitFor(() => {
      // Sunk embedded strips stay 34px tall; the left time marker carries the real 120px span.
      expect(screen.getByTestId('timeline-strip-c-fixed').style.height).toBe('34px')
      expect(screen.getByTestId('timeline-marker-c-fixed').style.height).toBe('120px')
    })
    expect(api.lockCommitment).not.toHaveBeenCalled()
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 8')
    expect(screen.getByTestId('pending-replan-indicator')).toHaveTextContent('1 段')
    expect(screen.getByTestId('timeline-strip-c-fixed')).toHaveAttribute('data-state', 'fixed')

    await user.click(within(drawer).getByRole('button', { name: '解锁' }))
    await waitFor(() => expect(api.unlockCommitment).toHaveBeenCalledTimes(1))
    expect(api.unlockCommitment).toHaveBeenCalledWith('c-fixed', 8, expect.any(String))
    await waitFor(() => {
      expect(screen.getByTestId('flexible-card-c-fixed')).toBeInTheDocument()
    })
    expect(screen.getByTestId('timeline-strip-c-fixed')).toHaveAttribute('data-state', 'flexible')
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 9')

    await user.click(within(drawer).getByRole('button', { name: '删除' }))
    await waitFor(() => expect(api.deleteCommitment).toHaveBeenCalledTimes(1))
    expect(api.deleteCommitment).toHaveBeenCalledWith('c-fixed', 9, expect.any(String))
    await waitFor(() => {
      expect(screen.queryByTestId('detail-drawer')).not.toBeInTheDocument()
    })
    expect(screen.queryByTestId('timeline-strip-c-fixed')).not.toBeInTheDocument()
    expect(screen.queryByTestId('flexible-card-c-fixed')).not.toBeInTheDocument()
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 10')

    const keys = [
      vi.mocked(api.patchCommitment).mock.calls[0][3],
      vi.mocked(api.unlockCommitment).mock.calls[0][2],
      vi.mocked(api.deleteCommitment).mock.calls[0][2],
    ]
    expect(keys.every((key) => typeof key === 'string' && key.length > 0)).toBe(true)
    expect(new Set(keys).size).toBe(3)
  })

  it('locks a Flexible commitment from the drawer and sinks its card', async () => {
    const user = userEvent.setup()
    const api = makeApi()
    renderApp(api)

    const strip = await screen.findByTestId('timeline-strip-c-flex')
    await user.click(strip)
    const drawer = screen.getByTestId('detail-drawer')
    expect(drawer).toHaveTextContent('健身')

    await user.click(within(drawer).getByRole('button', { name: '锁定' }))
    await waitFor(() => expect(api.lockCommitment).toHaveBeenCalledTimes(1))
    expect(api.lockCommitment).toHaveBeenCalledWith('c-flex', 7, expect.any(String))
    await waitFor(() => {
      expect(screen.getByTestId('timeline-strip-c-flex')).toHaveAttribute('data-state', 'fixed')
    })
    expect(screen.queryByTestId('flexible-card-c-flex')).not.toBeInTheDocument()
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 8')
    expect(screen.queryByTestId('pending-replan-indicator')).not.toBeInTheDocument()
  })

  it('opens baseline sleep in the drawer and locks it via the sleep block endpoint', async () => {
    const user = userEvent.setup()
    const api = makeApi()
    vi.mocked(api.lockSleepBlock).mockResolvedValueOnce(
      sleepMutation(baselineSleep, {
        timing: 'fixed',
        locked: true,
        flexible: false,
        pinned: true,
        input_revision: 8,
      }),
    )
    renderApp(api)

    const baseline = await screen.findByTestId('timeline-strip-sleep-base')
    await user.click(baseline)
    const drawer = screen.getByTestId('detail-drawer')
    expect(drawer).toHaveTextContent('基线睡眠')
    expect(drawer).toHaveTextContent('22:00')
    expect(drawer).toHaveTextContent('06:00')

    await user.click(within(drawer).getByRole('button', { name: '锁定' }))
    await waitFor(() => expect(api.lockSleepBlock).toHaveBeenCalledTimes(1))
    expect(api.lockSleepBlock).toHaveBeenCalledWith('sleep-base', 7, expect.any(String))
    await waitFor(() => {
      expect(screen.getByTestId('timeline-strip-sleep-base')).toHaveAttribute('data-state', 'fixed')
    })
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 8')
  })

  it('unlocks and deletes a locked Sleep Block from the drawer with unique keys', async () => {
    const user = userEvent.setup()
    const api = makeApi()
    vi.mocked(api.unlockSleepBlock).mockResolvedValueOnce(
      sleepMutation(lockedSleep, {
        timing: 'flexible',
        locked: false,
        flexible: true,
        pinned: false,
        input_revision: 8,
        pending_replan_segments: [SEGMENT_1],
        pending_replan: pendingSummary([SEGMENT_1]),
        replan_required: true,
      }),
    )
    vi.mocked(api.deleteSleepBlock).mockResolvedValueOnce({
      ...sleepMutation(lockedSleep, {
        timing: 'flexible',
        locked: false,
        flexible: true,
        input_revision: 9,
        pending_replan_segments: [SEGMENT_1],
        pending_replan: pendingSummary([SEGMENT_1]),
        replan_required: true,
      }),
      deleted: true,
    })
    renderApp(api)

    const strip = await screen.findByTestId('timeline-strip-sleep-locked')
    await user.click(strip)
    const drawer = screen.getByTestId('detail-drawer')

    await user.click(within(drawer).getByRole('button', { name: '解锁' }))
    await waitFor(() => expect(api.unlockSleepBlock).toHaveBeenCalledTimes(1))
    expect(api.unlockSleepBlock).toHaveBeenCalledWith('sleep-locked', 7, expect.any(String))
    await waitFor(() => {
      expect(screen.getByTestId('flexible-card-sleep-locked')).toBeInTheDocument()
    })
    expect(screen.getByTestId('timeline-strip-sleep-locked')).toHaveAttribute(
      'data-state',
      'flexible',
    )

    await user.click(within(drawer).getByRole('button', { name: '删除' }))
    await waitFor(() => expect(api.deleteSleepBlock).toHaveBeenCalledTimes(1))
    expect(api.deleteSleepBlock).toHaveBeenCalledWith('sleep-locked', 8, expect.any(String))
    const keys = [
      vi.mocked(api.unlockSleepBlock).mock.calls[0][2],
      vi.mocked(api.deleteSleepBlock).mock.calls[0][2],
    ]
    expect(new Set(keys).size).toBe(2)
    await waitFor(() => {
      expect(screen.queryByTestId('detail-drawer')).not.toBeInTheDocument()
    })
    expect(screen.queryByTestId('flexible-card-sleep-locked')).not.toBeInTheDocument()
    expect(screen.queryByTestId('timeline-strip-sleep-locked')).not.toBeInTheDocument()
  })

  it('edits a cropped Flexible commitment against its visible window', async () => {
    const user = userEvent.setup()
    const api = makeApi()
    const croppedState = baseState({
      commitments: [flexibleCommitment],
      sleep_blocks: [
        {
          ...baselineSleep,
          id: 'sleep-crop',
          event_id: 'sleep-crop',
          block_id: 'crop-sleep',
          timing: 'flexible',
          source: 'agent',
          start_utc: '2026-06-02T14:00:00Z',
          end_utc: '2026-06-02T15:30:00Z',
          duration_minutes: 90,
        },
      ],
    })
    vi.mocked(api.getScheduleState).mockResolvedValue(croppedState)
    renderApp(api)

    const strip = await screen.findByTestId('timeline-strip-c-flex')
    expect(strip).toHaveAttribute('data-cropped', 'left')
    await user.click(strip)
    const drawer = screen.getByTestId('detail-drawer')
    const startInput = within(drawer).getByLabelText('开始时间') as HTMLInputElement
    const endInput = within(drawer).getByLabelText('结束时间') as HTMLInputElement
    expect(startInput.value).toBe('2026-06-02T15:30')
    expect(endInput.value).toBe('2026-06-02T16:00')

    fireEvent.change(endInput, { target: { value: '2026-06-02T16:30' } })
    await user.click(within(drawer).getByRole('button', { name: '保存时间' }))

    await waitFor(() => expect(api.patchCommitment).toHaveBeenCalledTimes(1))
    expect(api.patchCommitment).toHaveBeenCalledWith(
      'c-flex',
      {
        startUtc: '2026-06-02T15:30:00.000Z',
        endUtc: '2026-06-02T16:30:00.000Z',
      },
      7,
      expect.any(String),
    )
    expect(api.lockCommitment).not.toHaveBeenCalled()
  })

  it('right-swiping a flexible Sleep Block locks it through the sleep block endpoint', async () => {
    const api = makeApi()
    const flexibleSleep: SleepBlockRecord = {
      ...baselineSleep,
      id: 'sleep-new',
      event_id: 'sleep-new',
      block_id: 'new-1',
      source: 'replan',
      start_utc: '2026-06-04T13:00:00Z',
      end_utc: '2026-06-04T14:00:00Z',
      duration_minutes: 60,
    }
    const state = baseState({ sleep_blocks: [baselineSleep, lockedSleep, flexibleSleep] })
    vi.mocked(api.getScheduleState).mockResolvedValue(state)
    vi.mocked(api.lockSleepBlock).mockResolvedValueOnce(
      sleepMutation(flexibleSleep, {
        timing: 'fixed',
        locked: true,
        flexible: false,
        pinned: true,
        input_revision: 8,
      }),
    )
    renderApp(api)

    const card = await screen.findByTestId('flexible-card-sleep-new')
    swipe(card, 140)

    await waitFor(() => expect(api.lockSleepBlock).toHaveBeenCalledTimes(1))
    expect(api.lockSleepBlock).toHaveBeenCalledWith('sleep-new', 7, expect.any(String))
    await waitFor(() => {
      expect(screen.getByTestId('timeline-strip-sleep-new')).toHaveAttribute('data-state', 'fixed')
    })
    expect(screen.queryByTestId('flexible-card-sleep-new')).not.toBeInTheDocument()
  })
})
