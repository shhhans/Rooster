import { describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { RoosterApp } from '../RoosterApp'
import { RoosterApiError, type RoosterApi } from '../api/client'
import type {
  CommitmentMutationResult,
  CommitmentRecord,
  ImportResult,
  PendingReplanSegment,
  ProposeResult,
  ReplanResult,
  ReplanWindow,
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

const SEGMENT_DAY1: PendingReplanSegment = {
  segment_id: 'seg-day1',
  start_utc: '2026-06-02T15:00:00Z',
  end_utc: '2026-06-02T16:00:00Z',
  duration_minutes: 60,
  action: 'drag',
  actions: ['drag'],
  item_ids: ['c-flex'],
}

const SEGMENT_DAY10: PendingReplanSegment = {
  segment_id: 'seg-day10',
  start_utc: '2026-06-11T10:00:00Z',
  end_utc: '2026-06-11T11:00:00Z',
  duration_minutes: 60,
  action: 'refuse',
  actions: ['refuse'],
  item_ids: ['sleep-old'],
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

function baseState(overrides: Partial<ScheduleState> = {}): ScheduleState {
  return {
    user_id: 'Eva',
    input_revision: 7,
    pending_replan_segments: [],
    pending_replan: pendingSummary([]),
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
    proposeSchedule: vi.fn(
      async (
        _userId: string,
        _message: string,
        _inputRevision: number,
        _idempotencyKey: string,
      ): Promise<ProposeResult> => ({
        status: 'committed',
        input_revision: 8,
        commitments: [],
        changed_sleep_ids: [],
      }),
    ),
    replanSchedule: vi.fn(
      async (
        _userId: string,
        _windows: ReplanWindow[],
        _inputRevision: number,
        _idempotencyKey: string,
      ): Promise<ReplanResult> => ({
        ok: true,
        status: 'replanned',
        input_revision: 8,
        changed_sleep_ids: [],
        sleep_blocks: [],
        pending_replan_segments: [],
        pending_replan: pendingSummary([]),
        has_pending_replan: false,
      }),
    ),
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
        pending_replan_segments: [SEGMENT_DAY1],
        pending_replan: pendingSummary([SEGMENT_DAY1]),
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
          pending_replan_segments: [SEGMENT_DAY1],
          pending_replan: pendingSummary([SEGMENT_DAY1]),
          replan_required: true,
        })
      },
    ),
    deleteCommitment: vi.fn(async (id: string): Promise<CommitmentMutationResult> => ({
      ...commitmentMutation(finding(id), {
        input_revision: 8,
        pending_replan_segments: [SEGMENT_DAY1],
        pending_replan: pendingSummary([SEGMENT_DAY1]),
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
        pending_replan_segments: [SEGMENT_DAY1],
        pending_replan: pendingSummary([SEGMENT_DAY1]),
        replan_required: true,
      }),
    ),
    deleteSleepBlock: vi.fn(async (id: string): Promise<SleepBlockMutationResult> => ({
      ...sleepMutation(sleepFinding(id), {
        input_revision: 8,
        pending_replan_segments: [SEGMENT_DAY1],
        pending_replan: pendingSummary([SEGMENT_DAY1]),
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

function swipe(element: HTMLElement, dx: number, pointerId = 1) {
  const x = 220
  const y = 300
  fireEvent.pointerDown(element, { clientX: x, clientY: y, pointerId, pointerType: 'touch' })
  fireEvent.pointerMove(element, {
    clientX: x + dx,
    clientY: y,
    pointerId,
    pointerType: 'touch',
  })
  fireEvent.pointerUp(element, {
    clientX: x + dx,
    clientY: y,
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

describe('bottom natural-language scheduling input', () => {
  it('sends a sentence to propose with revision + idempotency key, shows loading, and renders Fixed strips vs Flexible cards', async () => {
    const user = userEvent.setup()
    const fixedDentist: CommitmentRecord = {
      id: 'c-dentist',
      commitment_id: 'c-dentist',
      title: '牙医预约',
      kind: 'commitment',
      timing: 'fixed',
      locked: true,
      flexible: false,
      start_utc: '2026-06-02T15:00:00Z',
      end_utc: '2026-06-02T16:00:00Z',
      duration_minutes: 60,
      timezone: 'UTC',
    }
    const proposedGym: CommitmentRecord = {
      id: 'c-gym',
      commitment_id: 'c-gym',
      title: '健身',
      kind: 'commitment',
      timing: 'flexible',
      locked: false,
      flexible: true,
      start_utc: '2026-06-03T07:00:00Z',
      end_utc: '2026-06-03T09:00:00Z',
      duration_minutes: 120,
      timezone: 'UTC',
    }
    const proposedSleep: SleepBlockRecord = {
      id: 'sleep-proposed',
      event_id: 'sleep-proposed',
      block_id: 'sleep-block-1',
      track: 'sleep',
      title: 'sleep',
      role: 'main',
      timing: 'flexible',
      locked: false,
      flexible: true,
      start_utc: '2026-06-03T14:00:00Z',
      end_utc: '2026-06-03T15:00:00Z',
      duration_minutes: 60,
      timezone: 'UTC',
      realization: 'planned',
      source: 'agent',
    }

    let serverState = baseState({ commitments: [], sleep_blocks: [baselineSleep] })
    let releasePropose!: () => void
    const proposeGate = new Promise<void>((resolve) => {
      releasePropose = resolve
    })
    const api = makeApi({
      getScheduleState: vi.fn(async () => serverState),
      listScheduleEvents: vi.fn(async () => [dutyEvent]),
    })
    vi.mocked(api.proposeSchedule).mockImplementation(async () => {
      await proposeGate
      serverState = baseState({
        input_revision: 8,
        commitments: [fixedDentist, proposedGym],
        sleep_blocks: [baselineSleep, proposedSleep],
      })
      return {
        status: 'committed',
        input_revision: 8,
        commitments: [
          {
            action: 'create',
            id: 'c-dentist',
            commitment_id: 'c-dentist',
            title: '牙医预约',
            timing: 'fixed',
            locked: true,
            flexible: false,
            start_utc: '2026-06-02T15:00:00Z',
            end_utc: '2026-06-02T16:00:00Z',
            original_start_utc: '2026-06-02T15:00:00Z',
            original_end_utc: '2026-06-02T16:00:00Z',
            intrusion_status: 'intact',
            timezone: 'UTC',
            duration_minutes: 60,
          },
          {
            action: 'create',
            id: 'c-gym',
            commitment_id: 'c-gym',
            title: '健身',
            timing: 'flexible',
            locked: false,
            flexible: true,
            start_utc: '2026-06-03T07:00:00Z',
            end_utc: '2026-06-03T09:00:00Z',
            original_start_utc: '2026-06-03T07:00:00Z',
            original_end_utc: '2026-06-03T09:00:00Z',
            intrusion_status: 'intact',
            timezone: 'UTC',
            duration_minutes: 120,
          },
        ],
        changed_sleep_ids: ['sleep-block-1'],
        unchanged_sleep_ids: ['base-1'],
        sleep_changes: { has_changes: true },
        assistant_message: '已安排健身并调整睡眠',
      } satisfies ProposeResult
    })

    renderApp(api)
    await screen.findByTestId('timeline-strip-duty-1')

    const input = screen.getByLabelText('自然语言排程输入')
    await user.type(input, '明天下午两点到六点找个时间健身')
    await user.click(screen.getByRole('button', { name: '发送排程' }))

    await waitFor(() => expect(api.proposeSchedule).toHaveBeenCalledTimes(1))
    expect(api.proposeSchedule).toHaveBeenCalledWith(
      'Eva',
      '明天下午两点到六点找个时间健身',
      7,
      expect.any(String),
    )
    const key = vi.mocked(api.proposeSchedule).mock.calls[0][3]
    expect(key.length).toBeGreaterThan(0)

    // Loading state is clear while the agent turn is in flight.
    expect(screen.getByTestId('nl-loading')).toBeInTheDocument()
    expect(screen.queryByTestId('timeline-strip-c-gym')).not.toBeInTheDocument()

    await act(async () => {
      releasePropose()
    })

    // Fixed lands directly as a settled strip; Flexible + changed sleep float cards.
    await waitFor(() => {
      expect(screen.getByTestId('timeline-strip-c-dentist')).toHaveAttribute('data-state', 'fixed')
    })
    expect(screen.queryByTestId('flexible-card-c-dentist')).not.toBeInTheDocument()
    expect(screen.getByTestId('timeline-strip-c-gym')).toHaveAttribute('data-state', 'flexible')
    expect(screen.getByTestId('flexible-card-c-gym')).toBeInTheDocument()
    expect(screen.getByTestId('flexible-card-sleep-proposed')).toBeInTheDocument()
    expect(screen.queryByTestId('flexible-card-sleep-base')).not.toBeInTheDocument()
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 8')
    expect(screen.queryByTestId('nl-loading')).not.toBeInTheDocument()
    expect(input).toHaveValue('')

    // No global accept-proposal or whole-turn undo controls.
    expect(screen.queryByRole('button', { name: /接受方案|撤销/ })).not.toBeInTheDocument()
  })

  it('renders a natural-language gym commitment cropped on one side against its proposed sleep block', async () => {
    const user = userEvent.setup()
    const croppedGym: CommitmentRecord = {
      id: 'c-gym',
      commitment_id: 'c-gym',
      title: '健身',
      kind: 'commitment',
      timing: 'flexible',
      locked: false,
      flexible: true,
      start_utc: '2026-06-02T15:30:00Z',
      end_utc: '2026-06-02T16:00:00Z',
      duration_minutes: 30,
      timezone: 'UTC',
    }
    const proposedSleep: SleepBlockRecord = {
      id: 'sleep-new',
      event_id: 'sleep-new',
      block_id: 'sleep-block-1',
      track: 'sleep',
      title: 'sleep',
      role: 'main',
      timing: 'flexible',
      locked: false,
      flexible: true,
      start_utc: '2026-06-02T14:00:00Z',
      end_utc: '2026-06-02T15:30:00Z',
      duration_minutes: 90,
      timezone: 'UTC',
      realization: 'planned',
      source: 'agent',
    }
    let serverState = baseState({ commitments: [], sleep_blocks: [] })
    const api = makeApi({
      getScheduleState: vi.fn(async () => serverState),
    })
    vi.mocked(api.proposeSchedule).mockImplementation(async () => {
      serverState = baseState({
        input_revision: 8,
        commitments: [croppedGym],
        sleep_blocks: [proposedSleep],
      })
      return {
        status: 'committed',
        input_revision: 8,
        commitments: [
          {
            action: 'create',
            id: 'c-gym',
            commitment_id: 'c-gym',
            title: '健身',
            timing: 'flexible',
            locked: false,
            flexible: true,
            start_utc: '2026-06-02T15:30:00Z',
            end_utc: '2026-06-02T16:00:00Z',
            requested_start_utc: '2026-06-02T15:00:00Z',
            requested_end_utc: '2026-06-02T16:00:00Z',
            original_start_utc: '2026-06-02T15:00:00Z',
            original_end_utc: '2026-06-02T16:00:00Z',
            intrusion_status: 'cropped_left',
            timezone: 'UTC',
            duration_minutes: 30,
          },
        ],
        changed_sleep_ids: ['sleep-block-1'],
        unchanged_sleep_ids: [],
        sleep_changes: { has_changes: true },
        assistant_message: '已安排健身，睡眠会占用开始前半小时',
      } satisfies ProposeResult
    })

    renderApp(api)
    await screen.findByTestId('timeline-strip-duty-1')

    await user.type(screen.getByLabelText('自然语言排程输入'), '明天下午三点到四点健身')
    await user.click(screen.getByRole('button', { name: '发送排程' }))

    await waitFor(() => {
      expect(screen.getByTestId('timeline-strip-c-gym')).toHaveAttribute('data-cropped', 'left')
    })
    const strip = screen.getByTestId('timeline-strip-c-gym')
    expect(strip.style.height).toBe('40px') // visible 30 min at 80px/hour
    const ghost = screen.getByTestId('timeline-strip-ghost-c-gym')
    expect(ghost).toHaveAttribute('data-state', 'cropped')
    expect(ghost).toHaveAttribute('data-crop-side', 'left')

    const card = screen.getByTestId('flexible-card-c-gym')
    expect(card).toHaveTextContent('原 15:00 – 16:00')
    expect(card).toHaveTextContent('可见 15:30 – 16:00')
    expect(screen.getByTestId('flexible-card-sleep-new')).toBeInTheDocument()
  })

  it('shows a clear error state and leaves the timeline untouched when propose fails', async () => {
    const user = userEvent.setup()
    let rejectPropose!: (error: unknown) => void
    const api = makeApi()
    vi.mocked(api.proposeSchedule).mockImplementation(
      () =>
        new Promise<ProposeResult>((_resolve, reject) => {
          rejectPropose = reject
        }),
    )

    renderApp(api)
    await screen.findByTestId('flexible-card-c-flex')
    const beforeStrips = screen.getAllByTestId(/^timeline-strip-/).map((el) => el.getAttribute('data-testid'))

    const input = screen.getByLabelText('自然语言排程输入')
    await user.type(input, '明天下午三点牙医预约')
    await user.click(screen.getByRole('button', { name: '发送排程' }))

    await waitFor(() => expect(screen.getByTestId('nl-loading')).toBeInTheDocument())

    await act(async () => {
      rejectPropose(new Error('模型服务暂不可用'))
    })

    await waitFor(() => {
      expect(screen.getByTestId('nl-error')).toHaveTextContent('模型服务暂不可用')
    })
    expect(screen.queryByTestId('nl-loading')).not.toBeInTheDocument()
    expect(input).toHaveValue('明天下午三点牙医预约')
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 7')
    const afterStrips = screen.getAllByTestId(/^timeline-strip-/).map((el) => el.getAttribute('data-testid'))
    expect(afterStrips).toEqual(beforeStrips)
    expect(screen.getByTestId('flexible-card-c-flex')).toBeInTheDocument()
    expect(screen.queryByTestId('timeline-strip-c-dentist')).not.toBeInTheDocument()
    // Zero extra hydration writes after failure.
    expect(api.getScheduleState).toHaveBeenCalledTimes(1)
  })
})

describe('server-persisted pending replan button', () => {
  it('stays quiet after a right-swipe Fix', async () => {
    const api = makeApi()
    renderApp(api)

    const card = await screen.findByTestId('flexible-card-c-flex')
    expect(screen.queryByTestId('replan-sleep-button')).not.toBeInTheDocument()
    swipe(card, 140)
    await waitFor(() => expect(api.lockCommitment).toHaveBeenCalledTimes(1))
    await waitFor(() => {
      expect(screen.getByTestId('timeline-strip-c-flex')).toHaveAttribute('data-state', 'fixed')
    })
    expect(screen.queryByTestId('replan-sleep-button')).not.toBeInTheDocument()
  })

  it('does not illuminate on a zero-shift no-op drag', async () => {
    const api = makeApi()
    renderApp(api)

    await screen.findByTestId('flexible-card-c-flex')
    dragCard(screen.getByTestId('card-drag-handle-c-flex'), 0)
    await act(async () => {
      await Promise.resolve()
    })
    expect(api.patchCommitment).not.toHaveBeenCalled()
    expect(screen.queryByTestId('replan-sleep-button')).not.toBeInTheDocument()
  })

  it('illuminates after unfix (long-press unlock)', async () => {
    const api = makeApi()
    renderApp(api)

    const strip = await screen.findByTestId('timeline-strip-c-fixed')
    fireEvent.pointerDown(strip, { clientX: 50, clientY: 50, pointerId: 2 })
    await waitPastLongPress()
    await waitFor(() => expect(api.unlockCommitment).toHaveBeenCalledTimes(1))
    fireEvent.pointerUp(strip, { clientX: 50, clientY: 50, pointerId: 2 })

    await waitFor(() => {
      expect(screen.getByTestId('replan-sleep-button')).toBeInTheDocument()
    })
    expect(screen.getByTestId('pending-replan-indicator')).toHaveTextContent('1 段')
  })

  it('illuminates after drag', async () => {
    const api = makeApi()
    renderApp(api)

    await screen.findByTestId('flexible-card-c-flex')
    expect(screen.queryByTestId('replan-sleep-button')).not.toBeInTheDocument()
    dragCard(screen.getByTestId('card-drag-handle-c-flex'), 40)
    await waitFor(() => expect(api.patchCommitment).toHaveBeenCalledTimes(1))
    await waitFor(() => {
      expect(screen.getByTestId('replan-sleep-button')).toBeInTheDocument()
    })
  })

  it('illuminates after refuse (left-swipe delete)', async () => {
    const api = makeApi()
    renderApp(api)

    const card = await screen.findByTestId('flexible-card-c-flex')
    swipe(card, -140)
    await waitFor(() => expect(api.deleteCommitment).toHaveBeenCalledTimes(1))
    await waitFor(() => {
      expect(screen.getByTestId('replan-sleep-button')).toBeInTheDocument()
    })
  })

  it('hydrates pending segments on refresh and submits distant-day windows separately', async () => {
    const user = userEvent.setup()
    const state = baseState({
      pending_replan_segments: [SEGMENT_DAY1, SEGMENT_DAY10],
      pending_replan: pendingSummary([SEGMENT_DAY1, SEGMENT_DAY10]),
      has_pending_replan: true,
    })
    const api = makeApi({
      getScheduleState: vi.fn(async () => state),
    })
    vi.mocked(api.replanSchedule).mockResolvedValueOnce({
      ok: true,
      status: 'replanned',
      input_revision: 8,
      base_revision: 7,
      windows: [
        { window_start_utc: SEGMENT_DAY1.start_utc, window_end_utc: SEGMENT_DAY1.end_utc },
        { window_start_utc: SEGMENT_DAY10.start_utc, window_end_utc: SEGMENT_DAY10.end_utc },
      ],
      changed_sleep_ids: [],
      unchanged_sleep_ids: [],
      removed_sleep_ids: [],
      sleep_blocks: [baselineSleep, lockedSleep],
      pending_replan_segments: [],
      pending_replan: pendingSummary([]),
      has_pending_replan: false,
    })

    renderApp(api)
    const button = await screen.findByTestId('replan-sleep-button')
    expect(button).toHaveTextContent('重排睡眠')
    expect(screen.getByTestId('pending-replan-indicator')).toHaveTextContent('2 段')

    await user.click(button)
    await waitFor(() => expect(api.replanSchedule).toHaveBeenCalledTimes(1))
    expect(api.replanSchedule).toHaveBeenCalledWith(
      'Eva',
      [
        { window_start_utc: SEGMENT_DAY1.start_utc, window_end_utc: SEGMENT_DAY1.end_utc },
        { window_start_utc: SEGMENT_DAY10.start_utc, window_end_utc: SEGMENT_DAY10.end_utc },
      ],
      7,
      expect.any(String),
    )
    const key = vi.mocked(api.replanSchedule).mock.calls[0][3]
    expect(key.length).toBeGreaterThan(0)

    await waitFor(() => {
      expect(screen.queryByTestId('replan-sleep-button')).not.toBeInTheDocument()
    })
    expect(screen.queryByTestId('pending-replan-indicator')).not.toBeInTheDocument()
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 8')
  })
})

describe('local sleep replan', () => {
  it('floats only changed_sleep_ids as swipe cards and leaves unchanged/baseline sleep quiet', async () => {
    const user = userEvent.setup()
    const unchangedAgentSleep: SleepBlockRecord = {
      id: 'sleep-unchanged',
      event_id: 'sleep-unchanged',
      block_id: 'unchanged-1',
      track: 'sleep',
      title: 'sleep',
      role: 'main',
      timing: 'flexible',
      locked: false,
      flexible: true,
      start_utc: '2026-06-03T13:00:00Z',
      end_utc: '2026-06-03T14:00:00Z',
      duration_minutes: 60,
      timezone: 'UTC',
      realization: 'planned',
      source: 'agent',
    }
    const changedSleep: SleepBlockRecord = {
      id: 'sleep-changed',
      event_id: 'sleep-changed',
      block_id: 'changed-1',
      track: 'sleep',
      title: 'sleep',
      role: 'main',
      timing: 'flexible',
      locked: false,
      flexible: true,
      start_utc: '2026-06-02T14:00:00Z',
      end_utc: '2026-06-02T15:30:00Z',
      duration_minutes: 90,
      timezone: 'UTC',
      realization: 'planned',
      source: 'replan',
    }
    const state = baseState({
      pending_replan_segments: [SEGMENT_DAY1],
      pending_replan: pendingSummary([SEGMENT_DAY1]),
      has_pending_replan: true,
      commitments: [flexibleCommitment],
      sleep_blocks: [baselineSleep, lockedSleep, unchangedAgentSleep],
    })
    const api = makeApi({
      getScheduleState: vi.fn(async () => state),
    })
    vi.mocked(api.replanSchedule).mockResolvedValueOnce({
      ok: true,
      status: 'replanned',
      input_revision: 9,
      base_revision: 7,
      windows: [
        { window_start_utc: SEGMENT_DAY1.start_utc, window_end_utc: SEGMENT_DAY1.end_utc },
      ],
      changed_sleep_ids: ['changed-1'],
      unchanged_sleep_ids: ['base-1', 'locked-1', 'unchanged-1'],
      removed_sleep_ids: [],
      sleep_blocks: [baselineSleep, lockedSleep, unchangedAgentSleep, changedSleep],
      pending_replan_segments: [],
      pending_replan: pendingSummary([]),
      has_pending_replan: false,
    })

    renderApp(api)
    await screen.findByTestId('flexible-card-sleep-unchanged')

    await user.click(screen.getByTestId('replan-sleep-button'))
    await waitFor(() => expect(api.replanSchedule).toHaveBeenCalledTimes(1))

    await waitFor(() => {
      expect(screen.getByTestId('flexible-card-sleep-changed')).toBeInTheDocument()
    })
    expect(screen.getByTestId('timeline-strip-sleep-changed')).toHaveAttribute(
      'data-state',
      'flexible',
    )

    // Unchanged flexible sleep and baseline sleep both stay quiet strips without cards.
    expect(screen.queryByTestId('flexible-card-sleep-unchanged')).not.toBeInTheDocument()
    expect(screen.queryByTestId('flexible-card-sleep-base')).not.toBeInTheDocument()
    expect(screen.getByTestId('timeline-strip-sleep-unchanged')).toHaveAttribute(
      'data-state',
      'baseline',
    )
    expect(screen.getByTestId('timeline-strip-sleep-base')).toHaveAttribute(
      'data-state',
      'baseline',
    )
    // Remaining flexible commitment card is untouched.
    expect(screen.getByTestId('flexible-card-c-flex')).toBeInTheDocument()
    expect(screen.queryByTestId('replan-sleep-button')).not.toBeInTheDocument()
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 9')
  })

  it('keeps the timeline and pending replan intact on an infeasible 409 response', async () => {
    const user = userEvent.setup()
    const state = baseState({
      pending_replan_segments: [SEGMENT_DAY1],
      pending_replan: pendingSummary([SEGMENT_DAY1]),
      has_pending_replan: true,
    })
    const api = makeApi({
      getScheduleState: vi.fn(async () => state),
    })
    vi.mocked(api.replanSchedule).mockRejectedValueOnce(
      new RoosterApiError('solver could not find a feasible plan', 409, 'replan_infeasible', {
        detail: {
          error_code: 'replan_infeasible',
          error: 'REPLAN_INFEASIBLE',
          message: 'solver could not find a feasible plan',
          status: 'infeasible',
          failure_classification: 'infeasible',
          reason_code: 'no_feasible_plan',
          ok: false,
          applied: false,
          written: false,
          changed_sleep_ids: [],
          unchanged_sleep_ids: ['base-1', 'locked-1'],
          removed_sleep_ids: [],
        },
      }),
    )

    renderApp(api)
    const replanButton = await screen.findByTestId('replan-sleep-button')
    const beforeStrips = screen.getAllByTestId(/^timeline-strip-/).map((el) => el.getAttribute('data-testid'))
    const beforeCard = screen.getByTestId('flexible-card-c-flex').textContent

    await user.click(replanButton)

    const error = await screen.findByTestId('replan-error')
    expect(error).toHaveTextContent(/重排睡眠不可行/)
    expect(error).toHaveTextContent(/feasible plan|no_feasible_plan/)
    expect(error).toHaveTextContent(/待重排/)

    // Zero timeline overwrite, pending prompt and revision preserved.
    expect(screen.getByTestId('replan-sleep-button')).toBeInTheDocument()
    expect(screen.getByTestId('pending-replan-indicator')).toHaveTextContent('1 段')
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 7')
    const afterStrips = screen.getAllByTestId(/^timeline-strip-/).map((el) => el.getAttribute('data-testid'))
    expect(afterStrips).toEqual(beforeStrips)
    expect(screen.getByTestId('flexible-card-c-flex').textContent).toBe(beforeCard)
    expect(screen.queryByTestId('flexible-card-sleep-changed')).not.toBeInTheDocument()
    expect(api.getScheduleState).toHaveBeenCalledTimes(1)
  })

  it('preserves pending replan and shows an actionable error on a network failure', async () => {
    const user = userEvent.setup()
    const state = baseState({
      pending_replan_segments: [SEGMENT_DAY1],
      pending_replan: pendingSummary([SEGMENT_DAY1]),
      has_pending_replan: true,
    })
    const api = makeApi({
      getScheduleState: vi.fn(async () => state),
    })
    vi.mocked(api.replanSchedule).mockRejectedValueOnce(new Error('connection reset'))

    renderApp(api)
    await user.click(await screen.findByTestId('replan-sleep-button'))

    const error = await screen.findByTestId('replan-error')
    expect(error).toHaveTextContent('connection reset')
    expect(error).toHaveTextContent(/已保留待重排/)
    expect(screen.getByTestId('replan-sleep-button')).toBeInTheDocument()
    expect(screen.getByTestId('pending-replan-indicator')).toHaveTextContent('1 段')
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 7')
  })
})
