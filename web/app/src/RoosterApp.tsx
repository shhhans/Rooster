import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { Check, X } from 'lucide-react'
import { roosterApi, toBackendProfile, type RoosterApi } from './api/client'
import type {
  ImportResult,
  RoosterProfile,
  RosterParseProgress,
  RosterParsingState,
  RosterPreview,
  ScheduleState,
} from './api/types'
import { AppMenuDrawer } from './components/AppMenuDrawer'
import { CalibratedTimeline } from './components/CalibratedTimeline'
import { MobileHeader } from './components/MobileHeader'
import { RosterParsingStatus } from './components/RosterParsingStatus'
import { RosterPreviewModal } from './components/RosterPreviewModal'
import { buildTimelineItems } from './timeline/buildTimelineItems'
import type { TimelineCategory, TimelineItem } from './types/schedule'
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
  items: TimelineItem[]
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
  const [hydrated, setHydrated] = useState<HydratedTimeline>({ state: null, items: [] })
  const [timelineStatus, setTimelineStatus] = useState('')
  const [toastMessage, setToastMessage] = useState<string | null>(null)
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

  const showToast = useCallback((message: string) => {
    setToastMessage(message)
    if (toastTimer.current !== null) window.clearTimeout(toastTimer.current)
    toastTimer.current = window.setTimeout(() => setToastMessage(null), 3500)
  }, [])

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
      setHydrated({ state: null, items: [] })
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
        setHydrated({
          state,
          items: buildTimelineItems({ scheduleEvents, sleepEvents, state }),
        })
        setTimelineStatus('')
      })
      .catch((error: unknown) => {
        if (!live) return
        setHydrated({ state: null, items: [] })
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
            items={hydrated.items}
            selectedCategory={selectedCategory}
            originMs={originMs}
            nowMs={nowMs}
            focusMs={focusMs}
            timeZone={timeZone}
            jumpRequest={jumpRequest}
            onVisibleRangeChange={handleVisibleRangeChange}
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

      {toastMessage && (
        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.18 }}
          className="fixed bottom-5 left-1/2 -translate-x-1/2 z-[70] glass-card-elevated px-4 py-2 rounded-full border border-[#006564]/30 text-xs font-medium text-[#006564] flex items-center gap-2 shadow-xl whitespace-nowrap"
        >
          <Check className="w-3.5 h-3.5 text-emerald-600" />
          <span>{toastMessage}</span>
        </motion.div>
      )}
    </div>
  )
}

export default RoosterApp
