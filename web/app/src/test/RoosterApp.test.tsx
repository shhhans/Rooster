import { describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { RoosterApp } from '../RoosterApp'
import type { RoosterApi } from '../api/client'
import type {
  ImportResult,
  RoosterProfile,
  RosterParseProgress,
  RosterPreview,
  ScheduleState,
  TimelineEvent,
} from '../api/types'

const NOW = new Date('2026-06-02T09:00:00Z')
const FOCUS_DATE = '2026-06-02'

const baseProfile: RoosterProfile = {
  userId: 'Eva',
  homeTimezone: 'UTC',
  homeport: 'HKG',
  commuteMinutes: 120,
  preferredSleepStartHour: 23,
  sleepNeedHours: 8,
  habitWakeLocal: '07:00',
}

function baseState(overrides: Partial<ScheduleState> = {}): ScheduleState {
  return {
    user_id: 'Eva',
    input_revision: 7,
    pending_replan_segments: [],
    has_pending_replan: false,
    commitments: [],
    sleep_blocks: [],
    ...overrides,
  }
}

const rosterPreview: RosterPreview = {
  previewId: 'preview-1',
  fileSha256: 'a'.repeat(64),
  model: 'test-vision-model',
  proposal: {
    contract_version: 'roster-preview-v1',
    proposed_events: [
      {
        event_type: 'flight',
        confirm_required: true,
        schedule_payload: {
          flight_id: 'CX100',
          departure: '2026-06-10T00:00:00+00:00',
          arrival: '2026-06-10T02:00:00+00:00',
          origin_tz: 'Asia/Hong_Kong',
          destination_tz: 'Asia/Hong_Kong',
          pending: [],
        },
        timeline: {
          departure_local: '2026-06-10T08:00:00',
          departure_timezone: 'Asia/Hong_Kong',
        },
        raw: { origin: 'HKG', destination: 'TPE' },
        provenance: { page: 1, quote: 'CX100 HKG-TPE' },
      },
    ],
    unresolved_items: [],
    warnings: [],
  },
}

const importResult: ImportResult = {
  import_id: 'import-1',
  coverage_month: '2026-06',
  imported: [{ event_id: 'flight-1', title: 'flight', occurred_at_utc: '2026-06-10T00:00:00Z' }],
  pending_items: [],
  duplicates: [],
  unresolved_items: [],
  blank_days: [],
}

function makeApi(overrides: Partial<RoosterApi> = {}): RoosterApi {
  const base = {
    getScheduleState: vi.fn(async (_userId: string): Promise<ScheduleState> => baseState()),
    listScheduleEvents: vi.fn(
      async (_userId: string, _start: string, _end: string): Promise<TimelineEvent[]> => [],
    ),
    listSleepEvents: vi.fn(
      async (_userId: string, _start: string, _end: string): Promise<TimelineEvent[]> => [],
    ),
    saveCommuteSettings: vi.fn(async () => ({
      home_timezone: 'Asia/Hong_Kong',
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
      ): Promise<RosterPreview> => rosterPreview,
    ),
    confirmRoster: vi.fn(async () => importResult),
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
    lockCommitment: vi.fn(async (id: string) => ({
      id,
      commitment_id: id,
      timing: 'fixed' as const,
      locked: true,
      flexible: false,
      input_revision: 8,
      pending_replan_segments: [],
    })),
    unlockCommitment: vi.fn(async (id: string) => ({
      id,
      commitment_id: id,
      timing: 'flexible' as const,
      locked: false,
      flexible: true,
      input_revision: 8,
      pending_replan_segments: [],
    })),
    patchCommitment: vi.fn(async (id: string, patch: { startUtc?: string; endUtc?: string }) => ({
      id,
      commitment_id: id,
      timing: 'flexible' as const,
      locked: false,
      flexible: true,
      start_utc: patch.startUtc ?? null,
      end_utc: patch.endUtc ?? null,
      input_revision: 8,
      pending_replan_segments: [],
    })),
    deleteCommitment: vi.fn(async (id: string) => ({
      id,
      commitment_id: id,
      deleted: true,
      input_revision: 8,
      pending_replan_segments: [],
    })),
    lockSleepBlock: vi.fn(async (id: string) => ({
      id,
      event_id: id,
      timing: 'fixed' as const,
      locked: true,
      flexible: false,
      input_revision: 8,
      pending_replan_segments: [],
    })),
    unlockSleepBlock: vi.fn(async (id: string) => ({
      id,
      event_id: id,
      timing: 'flexible' as const,
      locked: false,
      flexible: true,
      input_revision: 8,
      pending_replan_segments: [],
    })),
    deleteSleepBlock: vi.fn(async (id: string) => ({
      id,
      event_id: id,
      deleted: true,
      input_revision: 8,
      pending_replan_segments: [],
    })),
  } satisfies RoosterApi
  return { ...base, ...overrides }
}

function renderApp(api: RoosterApi, options: {
  profile?: RoosterProfile
  confirmed?: boolean
} = {}) {
  return render(
    <RoosterApp
      api={api}
      initialProfile={options.profile ?? baseProfile}
      initialProfileConfirmed={options.confirmed ?? false}
      initialFocusDate={FOCUS_DATE}
      now={NOW}
    />,
  )
}

describe('RoosterApp live timeline hydration', () => {
  it('hydrates the real schedule/sleep endpoints and renders the 3 visual states', async () => {
    const state = baseState({
      input_revision: 7,
      has_pending_replan: true,
      pending_replan_segments: [
        {
          segment_id: 'seg-1',
          start_utc: '2026-06-02T15:00:00Z',
          end_utc: '2026-06-02T16:00:00Z',
          duration_minutes: 60,
          action: 'unfix',
          actions: ['unfix'],
          item_ids: ['c-flex'],
        },
        {
          segment_id: 'seg-2',
          start_utc: '2026-06-04T10:00:00Z',
          end_utc: '2026-06-04T11:00:00Z',
          duration_minutes: 60,
          action: 'drag',
          actions: ['drag'],
          item_ids: ['sleep-new'],
        },
      ],
      commitments: [
        {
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
        },
        {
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
        },
      ],
      sleep_blocks: [
        {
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
        },
        {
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
        },
        {
          id: 'sleep-new',
          event_id: 'sleep-new',
          block_id: 'new-1',
          track: 'sleep',
          title: 'sleep',
          role: 'main',
          timing: 'flexible',
          locked: false,
          flexible: true,
          start_utc: '2026-06-04T13:00:00Z',
          end_utc: '2026-06-04T14:00:00Z',
          duration_minutes: 60,
          timezone: 'UTC',
          realization: 'planned',
          source: 'replan',
        },
      ],
    })

    const scheduleEvents: TimelineEvent[] = [
      {
        event_id: 'duty-1',
        track: 'schedule',
        user_id: 'Eva',
        occurred_at_utc: '2026-06-02T18:00:00Z',
        timezone: 'UTC',
        source: 'system',
        status: 'planned',
        title: 'duty',
        payload: { end_utc: '2026-06-02T22:00:00Z' },
      },
      {
        event_id: 'commute-1',
        track: 'schedule',
        user_id: 'Eva',
        occurred_at_utc: '2026-06-02T16:00:00Z',
        timezone: 'UTC',
        source: 'system',
        status: 'planned',
        title: 'commute',
        payload: { end_utc: '2026-06-02T17:00:00Z' },
      },
      {
        // Raw copy of the commitment should be deduped in favor of schedule state.
        event_id: 'c-fixed',
        track: 'schedule',
        user_id: 'Eva',
        occurred_at_utc: '2026-06-02T10:00:00Z',
        timezone: 'UTC',
        source: 'user',
        status: 'planned',
        title: 'commitment',
        payload: { title: '牙医预约', timing: 'fixed', end_utc: '2026-06-02T11:00:00Z' },
      },
    ]
    const sleepEvents: TimelineEvent[] = [
      {
        event_id: 'sleep-actual',
        track: 'sleep',
        user_id: 'Eva',
        occurred_at_utc: '2026-05-31T23:00:00Z',
        timezone: 'UTC',
        source: 'user',
        status: 'occurred',
        title: 'sleep',
        realization: 'actual',
        sleep_end_utc: '2026-06-01T05:00:00Z',
        payload: { sleep_start: '2026-05-31T23:00:00', sleep_end: '2026-06-01T05:00:00' },
      },
    ]

    const api = makeApi({
      getScheduleState: vi.fn(async () => state),
      listScheduleEvents: vi.fn(async () => scheduleEvents),
      listSleepEvents: vi.fn(async () => sleepEvents),
    })

    renderApp(api)
    const duty = await screen.findByTestId('timeline-strip-duty-1')

    expect(api.getScheduleState).toHaveBeenCalledWith('Eva')
    expect(api.listScheduleEvents).toHaveBeenCalledWith(
      'Eva',
      expect.stringMatching(/^2026-05-30T/),
      expect.stringMatching(/^2026-06-08T/),
    )
    expect(api.listSleepEvents).toHaveBeenCalledWith(
      'Eva',
      expect.stringMatching(/^2026-05-30T/),
      expect.stringMatching(/^2026-06-08T/),
    )

    // State / revision / pending-replan hydration.
    expect(screen.getByTestId('revision-indicator')).toHaveTextContent('输入版本 7')
    const pending = screen.getByTestId('pending-replan-indicator')
    expect(pending).toHaveTextContent('待重排睡眠')
    expect(pending).toHaveTextContent('2 段')

    // State 1 — settled Fixed strips. Duty and Commute are external and read-only.
    const commute = screen.getByTestId('timeline-strip-commute-1')
    expect(duty).toHaveAttribute('data-state', 'fixed')
    expect(commute).toHaveAttribute('data-state', 'fixed')

    expect(duty).toHaveAttribute('data-external', 'true')
    expect(duty).toHaveAttribute('data-unlockable', 'false')
    expect(duty).toHaveClass('strip-duty')
    expect(commute).toHaveAttribute('data-external', 'true')
    expect(commute).toHaveAttribute('data-unlockable', 'false')
    expect(commute).toHaveClass('strip-commute')
    expect(commute).not.toHaveClass('strip-duty')

    const fixedCommitment = screen.getByTestId('timeline-strip-c-fixed')
    expect(screen.getAllByTestId('timeline-strip-c-fixed')).toHaveLength(1)
    expect(fixedCommitment).toHaveAttribute('data-state', 'fixed')
    expect(fixedCommitment).toHaveAttribute('data-category', 'commitment')
    expect(fixedCommitment).toHaveAttribute('data-external', 'false')
    expect(fixedCommitment).toHaveAttribute('data-unlockable', 'true')
    expect(fixedCommitment).toHaveClass('strip-fixed-commitment')
    expect(fixedCommitment).not.toHaveClass('strip-duty')
    expect(fixedCommitment).not.toHaveClass('strip-commute')

    const fixedSleep = screen.getByTestId('timeline-strip-sleep-locked')
    expect(fixedSleep).toHaveAttribute('data-state', 'fixed')
    expect(fixedSleep).toHaveClass('strip-fixed-sleep')
    expect(fixedSleep).toHaveAttribute('data-unlockable', 'true')
    expect(fixedSleep).toHaveTextContent('锁定睡眠')
    expect(fixedSleep).toHaveTextContent('22:00')
    expect(fixedSleep).toHaveTextContent('06:00')

    const actualSleep = screen.getByTestId('timeline-strip-sleep-actual')
    expect(actualSleep).toHaveAttribute('data-state', 'fixed')
    expect(actualSleep).toHaveAttribute('data-unlockable', 'false')

    // State 2 — untouched baseline sleep renders as a pale strip with no card slot.
    const baseline = screen.getByTestId('timeline-strip-sleep-base')
    expect(baseline).toHaveAttribute('data-state', 'baseline')
    expect(baseline).toHaveClass('strip-baseline-sleep')
    expect(baseline).toHaveTextContent('基线睡眠')
    expect(baseline).toHaveTextContent('22:00')
    expect(baseline).toHaveTextContent('06:00')
    expect(screen.queryByTestId('flexible-card-sleep-base')).not.toBeInTheDocument()

    // State 3 — flexible items render colored strips paired with floating card slots.
    const flexCommitment = screen.getByTestId('timeline-strip-c-flex')
    expect(flexCommitment).toHaveAttribute('data-state', 'flexible')
    expect(flexCommitment).toHaveClass('strip-flexible-commitment')
    const flexCard = screen.getByTestId('flexible-card-c-flex')
    expect(flexCard).toHaveTextContent('健身')
    expect(flexCard).toHaveTextContent('15:00 – 16:00')

    const flexSleep = screen.getByTestId('timeline-strip-sleep-new')
    expect(flexSleep).toHaveAttribute('data-state', 'flexible')
    expect(flexSleep).toHaveClass('strip-flexible-sleep')
    const sleepCard = screen.getByTestId('flexible-card-sleep-new')
    expect(sleepCard).toHaveTextContent('13:00 – 14:00')

    // Settled / baseline items never receive floating cards.
    expect(screen.queryByTestId('flexible-card-c-fixed')).not.toBeInTheDocument()
    expect(screen.queryByTestId('flexible-card-duty-1')).not.toBeInTheDocument()
    expect(screen.queryByTestId('flexible-card-commute-1')).not.toBeInTheDocument()
    expect(screen.queryByTestId('flexible-card-sleep-locked')).not.toBeInTheDocument()

    // No internal scheduling-model concepts leak into the rendered UI.
    const root = screen.getByTestId('rooster-app')
    expect(root.textContent ?? '').not.toMatch(/landscape|waking_landscape|pulls|tau_hours|target_pct/i)
  })

  it('shows flexible commitments cropped by a sleep block with explicit single-side geometry', async () => {
    const state = baseState({
      input_revision: 3,
      commitments: [
        {
          id: 'c-crop',
          commitment_id: 'c-crop',
          title: '力量训练',
          kind: 'commitment',
          timing: 'flexible',
          locked: false,
          flexible: true,
          start_utc: '2026-06-02T15:00:00Z',
          end_utc: '2026-06-02T16:00:00Z',
          duration_minutes: 60,
          timezone: 'UTC',
        },
      ],
      sleep_blocks: [
        {
          id: 'sleep-crop',
          event_id: 'sleep-crop',
          block_id: 'crop-sleep',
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
        },
      ],
    })
    const api = makeApi({ getScheduleState: vi.fn(async () => state) })
    renderApp(api)

    const strip = await screen.findByTestId('timeline-strip-c-crop')
    // Original 15:00-16:00 is cropped on the left by sleep until 15:30.
    expect(strip).toHaveAttribute('data-cropped', 'left')
    expect(strip.style.height).toBe('40px') // visible 30 minutes at 80px/hour
    const ghost = screen.getByTestId('timeline-strip-ghost-c-crop')
    expect(ghost).toHaveAttribute('data-state', 'cropped')
    expect(ghost.style.height).toBe('40px')

    const card = screen.getByTestId('flexible-card-c-crop')
    expect(card).toHaveTextContent('原 15:00 – 16:00')
    expect(card).toHaveTextContent('可见 15:30 – 16:00')

    // The cropping sleep block itself is flexible (newly proposed) so it floats a card.
    expect(screen.getByTestId('flexible-card-sleep-crop')).toBeInTheDocument()
  })
})

describe('RoosterApp mobile shell & setup utilities', () => {
  it('opens the app menu, saves profile/commute/baseline settings and confirms a roster preview', async () => {
    const user = userEvent.setup()
    const api = makeApi()
    renderApp(api, { confirmed: true })

    // Auto baseline hydration for the focused day.
    await waitFor(() => {
      expect(api.generateBaseline).toHaveBeenCalledWith(
        'Eva',
        FOCUS_DATE,
        expect.objectContaining({
          home_timezone: 'UTC',
          preferred_sleep_start_hour: 23,
          sleep_need_hours: 8,
          habit_wake_local: '07:00',
        }),
      )
    })

    await user.click(screen.getByRole('button', { name: '打开菜单' }))
    const drawer = screen.getByRole('dialog')
    expect(drawer).toHaveTextContent('设置与操作')
    expect(within(drawer).getByRole('button', { name: /导入班表/ })).toBeInTheDocument()
    expect(within(drawer).getByRole('button', { name: /生成基线/ })).toBeInTheDocument()

    await user.click(within(drawer).getByRole('button', { name: /用户与睡眠作息/ }))
    expect(within(drawer).getByLabelText('用户 ID')).toHaveValue('Eva')
    expect(within(drawer).getByLabelText('基地机场（IATA）')).toHaveValue('HKG')
    expect(within(drawer).getByLabelText('单程通勤（分钟，留空为 120）')).toHaveValue(120)

    await user.click(within(drawer).getByRole('button', { name: '保存设置' }))
    await waitFor(() => {
      expect(api.saveCommuteSettings).toHaveBeenCalledWith('Eva', 'HKG', 120)
      expect(api.generateRosterMonth).toHaveBeenCalledWith(
        'Eva',
        '2026-06',
        expect.objectContaining({ home_timezone: 'Asia/Hong_Kong' }),
      )
    })

    await user.click(within(drawer).getByRole('button', { name: '关闭菜单' }))
    const fileInput = screen.getByTestId('roster-file-input')
    const file = new File(['roster'], 'roster.pdf', { type: 'application/pdf' })
    fireEvent.change(fileInput, { target: { files: [file] } })

    const previewHeading = await screen.findByText('班表解析预览')
    const modal = previewHeading.closest('div')?.parentElement
    expect(modal).toBeTruthy()
    expect(screen.getByText('CX100')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: '确认保存班表' }))
    await waitFor(() => {
      expect(api.confirmRoster).toHaveBeenCalledWith(
        expect.objectContaining({
          userId: 'Eva',
          fileSha256: 'a'.repeat(64),
          coverageMonth: '2026-06',
          proposal: rosterPreview.proposal,
        }),
      )
    })
  })
})
