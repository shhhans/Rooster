import React, { useEffect, useRef, useState } from 'react'
import { Settings2, Sparkles, Upload, X } from 'lucide-react'
import type { RoosterProfile } from '../api/types'
import type { TimelineCategory } from '../types/schedule'

interface AppMenuDrawerProps {
  isOpen: boolean
  onClose: () => void
  profile: RoosterProfile
  hasProfile: boolean
  confirmed: boolean
  onProfileChange: (patch: Partial<RoosterProfile>) => void
  onConfirm: (confirmed: boolean) => void
  onImport: () => void
  importing: boolean
  onGenerateBaseline: () => void
  generatingBaseline: boolean
  selectedCategory: TimelineCategory | 'all'
  onSelectCategory: (category: TimelineCategory | 'all') => void
}

const CATEGORIES: Array<[TimelineCategory | 'all', string]> = [
  ['all', '全部'],
  ['duty', '执勤'],
  ['commute', '通勤'],
  ['sleep', '睡眠'],
  ['commitment', '个人日程'],
]

export const AppMenuDrawer: React.FC<AppMenuDrawerProps> = (props) => {
  const panel = useRef<HTMLElement>(null)
  const [page, setPage] = useState<'menu' | 'profile'>('menu')
  const close = useRef<HTMLButtonElement>(null)
  const returnFocus = useRef<HTMLElement | null>(null)
  const onClose = useRef(props.onClose)
  onClose.current = props.onClose

  useEffect(() => {
    if (!props.isOpen) {
      setPage('menu')
      return
    }
    returnFocus.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null
    close.current?.focus()
    const handle = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        onClose.current()
        return
      }
      if (event.key !== 'Tab' || !panel.current) return
      const items = [
        ...panel.current.querySelectorAll<HTMLElement>(
          'button:not([disabled]), input:not([disabled]), [tabindex="0"]',
        ),
      ]
      if (!items.length) return
      const first = items[0]
      const last = items[items.length - 1]
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }
    document.addEventListener('keydown', handle)
    return () => {
      document.removeEventListener('keydown', handle)
      returnFocus.current?.focus()
    }
  }, [props.isOpen])

  if (!props.isOpen) return null
  const update = props.onProfileChange

  return (
    <div
      className="fixed inset-0 z-[60] bg-black/35 backdrop-blur-[1px]"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) props.onClose()
      }}
    >
      <aside
        ref={panel}
        role="dialog"
        aria-modal="true"
        aria-labelledby="app-menu-title"
        className="absolute right-0 top-0 h-full w-full max-w-md overflow-y-auto bg-[#F8F7F4] shadow-2xl border-l border-[#006564]/15"
      >
        <div className="sticky top-0 z-10 flex items-center justify-between gap-3 border-b border-[#006564]/10 bg-[#F8F7F4]/95 px-5 py-4 backdrop-blur">
          <div>
            <h2 id="app-menu-title" className="font-semibold text-[#006564]">
              {page === 'profile' ? '用户与睡眠作息' : '设置与操作'}
            </h2>
            <p className="mt-0.5 text-xs text-neutral-500">按自己的节奏安排，随时可以调整</p>
          </div>
          <button
            ref={close}
            type="button"
            onClick={props.onClose}
            aria-label="关闭菜单"
            className="min-h-10 min-w-10 rounded-lg inline-flex items-center justify-center text-neutral-600 hover:bg-black/5 focus-visible:outline focus-visible:outline-2 focus-visible:outline-[#006564]"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="space-y-5 p-5">
          {page === 'menu' ? (
            <>
              <section aria-labelledby="menu-actions-title">
                <h3
                  id="menu-actions-title"
                  className="mb-2 flex items-center gap-2 text-sm font-medium text-[#1E2625]"
                >
                  <Settings2 className="h-4 w-4 text-[#006564]" />
                  快速操作
                </h3>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={props.onImport}
                    disabled={props.importing}
                    className="min-h-11 rounded-xl border border-[#006564]/15 bg-white px-3 py-2 text-left text-xs text-[#006564] disabled:opacity-40"
                  >
                    <Upload className="mr-1 inline h-4 w-4" />
                    {props.importing ? '正在处理…' : '导入班表'}
                  </button>
                  <button
                    type="button"
                    onClick={props.onGenerateBaseline}
                    disabled={props.generatingBaseline}
                    className="min-h-11 rounded-xl border border-[#006564]/15 bg-white px-3 py-2 text-left text-xs text-[#006564] disabled:opacity-40"
                  >
                    <Sparkles className="mr-1 inline h-4 w-4" />
                    {props.generatingBaseline ? '正在生成…' : '生成基线'}
                  </button>
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-neutral-500">
                  导入班表后先解析预览，确认后才会写入时间线；基线睡眠按居住时区与作息生成。
                </p>
              </section>

              <section aria-labelledby="menu-filter-title">
                <h3 id="menu-filter-title" className="mb-2 text-sm font-medium">
                  时间轴筛选
                </h3>
                <div className="flex flex-wrap gap-2">
                  {CATEGORIES.map(([key, label]) => (
                    <button
                      type="button"
                      key={key}
                      aria-pressed={props.selectedCategory === key}
                      onClick={() => props.onSelectCategory(key)}
                      className={`min-h-9 rounded-full border px-3 text-xs ${
                        props.selectedCategory === key
                          ? 'border-[#006564] bg-[#006564] text-white'
                          : 'border-neutral-200 bg-white text-neutral-600'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </section>

              <button
                type="button"
                onClick={() => setPage('profile')}
                className="w-full rounded-xl border border-[#006564]/15 bg-white px-4 py-3 text-left text-sm text-[#006564]"
              >
                用户与睡眠作息 <span aria-hidden="true" className="float-right">›</span>
                <span className="mt-1 block text-xs text-neutral-500">管理用户信息和作息偏好</span>
              </button>
            </>
          ) : (
            <section aria-labelledby="menu-profile-title">
              <button
                type="button"
                onClick={() => setPage('menu')}
                className="mb-4 text-sm text-[#006564]"
              >
                ‹ 返回菜单
              </button>
              <h3 id="menu-profile-title" className="mb-1 text-sm font-medium text-[#1E2625]">
                用户与睡眠作息
              </h3>
              <p className="mb-3 text-[11px] text-neutral-500">
                保存于此浏览器；生成计划前请核实每一项。
              </p>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
                <label className="flex flex-col gap-1">
                  用户 ID
                  <input
                    name="userId"
                    value={props.profile.userId}
                    onChange={(e) => update({ userId: e.target.value })}
                    className="min-h-10 rounded-lg border border-neutral-200 bg-white px-3"
                    placeholder="必填"
                    autoComplete="username"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  基地机场（IATA）
                  <input
                    value={props.profile.homeport ?? ''}
                    onChange={(e) => update({ homeport: e.target.value.toUpperCase() })}
                    className="min-h-10 rounded-lg border border-neutral-200 bg-white px-3"
                    placeholder="例如 HKG"
                    maxLength={3}
                  />
                </label>
                <label className="flex flex-col gap-1">
                  单程通勤（分钟，留空为 120）
                  <input
                    type="number"
                    min="0"
                    max="1440"
                    value={props.profile.commuteMinutes ?? ''}
                    onChange={(e) =>
                      update({
                        commuteMinutes: e.target.value === '' ? null : Number(e.target.value),
                      })
                    }
                    className="min-h-10 rounded-lg border border-neutral-200 bg-white px-3"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  基地时区（由机场确定）
                  <input
                    value={props.profile.homeTimezone}
                    readOnly
                    className="min-h-10 rounded-lg border border-neutral-200 bg-neutral-50 px-3"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  习惯入睡时间（小时）
                  <input
                    type="number"
                    min="0"
                    max="23.99"
                    step="0.25"
                    value={props.profile.preferredSleepStartHour}
                    onChange={(e) =>
                      update({ preferredSleepStartHour: Number(e.target.value) })
                    }
                    className="min-h-10 rounded-lg border border-neutral-200 bg-white px-3"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  睡眠需求（小时）
                  <input
                    type="number"
                    min="0.1"
                    max="24"
                    step="0.25"
                    value={props.profile.sleepNeedHours}
                    onChange={(e) => update({ sleepNeedHours: Number(e.target.value) })}
                    className="min-h-10 rounded-lg border border-neutral-200 bg-white px-3"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  习惯起床时间
                  <input
                    type="time"
                    value={props.profile.habitWakeLocal}
                    onChange={(e) => update({ habitWakeLocal: e.target.value })}
                    className="min-h-10 rounded-lg border border-neutral-200 bg-white px-3"
                  />
                </label>
              </div>
              <button
                type="button"
                onClick={() => props.onConfirm(true)}
                className="mt-4 min-h-10 rounded-xl bg-[#006564] px-4 py-2 text-sm text-white"
              >
                保存设置
              </button>
              <p role="status" className="mt-2 text-[11px] text-neutral-500">
                {props.hasProfile
                  ? '设置已保存，可以请求排程。'
                  : '请填写后保存设置；导入班表不需要完成此步骤。'}
              </p>
            </section>
          )}
        </div>
      </aside>
    </div>
  )
}
