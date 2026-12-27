import React, { useEffect, useRef, useState } from 'react'
import { Clock, Lock, Trash2, Unlock, X } from 'lucide-react'
import type { ActionOutcome, TimelineItem } from '../types/schedule'
import { formatDatetimeLocal, formatDuration, formatRange, parseDatetimeLocal } from '../utils/time'

export interface DetailDrawerProps {
  item: TimelineItem
  timeZone: string
  onClose: () => void
  onSaveTime: (
    item: TimelineItem,
    startUtc: string,
    endUtc: string,
  ) => Promise<ActionOutcome>
  onToggleLock: (item: TimelineItem) => Promise<ActionOutcome>
  onDelete: (item: TimelineItem) => Promise<ActionOutcome>
}

function statusLabel(item: TimelineItem): string {
  if (item.actual) return '实际睡眠 · 只读'
  if (item.external || item.category === 'duty' || item.category === 'commute') {
    return '外部约束 · 只读'
  }
  if (item.category === 'sleep' && item.visualState === 'baseline') return '基线睡眠'
  if (item.locked || item.visualState === 'fixed') return '已锁定 Fixed'
  return '可调整 Flexible'
}

export const DetailDrawer: React.FC<DetailDrawerProps> = ({
  item,
  timeZone,
  onClose,
  onSaveTime,
  onToggleLock,
  onDelete,
}) => {
  const readOnly = Boolean(
    item.external ||
      item.actual ||
      item.category === 'duty' ||
      item.category === 'commute',
  )
  const canResize = !readOnly && item.category === 'commitment'
  const canToggleLock = !readOnly
  const canDelete = !readOnly

  const [startValue, setStartValue] = useState(() =>
    formatDatetimeLocal(item.visibleStartUtc, timeZone),
  )
  const [endValue, setEndValue] = useState(() =>
    formatDatetimeLocal(item.visibleEndUtc, timeZone),
  )
  const [localError, setLocalError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const alive = useRef(true)

  useEffect(
    () => () => {
      alive.current = false
    },
    [],
  )

  useEffect(() => {
    setStartValue(formatDatetimeLocal(item.visibleStartUtc, timeZone))
    setEndValue(formatDatetimeLocal(item.visibleEndUtc, timeZone))
    setLocalError(null)
    // Reset the form only when the selected item window changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [item.id, item.visibleStartUtc, item.visibleEndUtc, timeZone])

  const isLocked = Boolean(item.locked || item.visualState === 'fixed')

  const handleSave = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!canResize || busy) return
    const startIso = parseDatetimeLocal(startValue, timeZone)
    const endIso = parseDatetimeLocal(endValue, timeZone)
    if (!startIso || !endIso) {
      setLocalError('请输入有效的开始与结束时间')
      return
    }
    if (Date.parse(endIso) <= Date.parse(startIso)) {
      setLocalError('结束时间必须晚于开始时间')
      return
    }
    setLocalError(null)
    setBusy(true)
    try {
      await onSaveTime(item, startIso, endIso)
    } finally {
      if (alive.current) setBusy(false)
    }
  }

  const handleToggleLock = async () => {
    if (!canToggleLock || busy) return
    setBusy(true)
    try {
      await onToggleLock(item)
    } finally {
      if (alive.current) setBusy(false)
    }
  }

  const handleDelete = async () => {
    if (!canDelete || busy) return
    setBusy(true)
    try {
      await onDelete(item)
    } finally {
      if (alive.current) setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex flex-col justify-end bg-black/25" data-testid="detail-drawer-backdrop" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="详情与操作"
        data-testid="detail-drawer"
        onClick={(event) => event.stopPropagation()}
        className="mx-auto w-full max-w-lg rounded-t-3xl border-t border-[#006564]/15 bg-[#FBFAF7] px-4 pb-6 pt-3 shadow-2xl"
      >
        <div className="mx-auto mb-3 h-1 w-10 rounded-full bg-neutral-300" aria-hidden="true" />
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <h2 className="truncate text-sm font-semibold text-[#1E2625]">{item.title}</h2>
            <p className="mt-0.5 text-[11px] text-neutral-500">
              {item.kindLabel} · {statusLabel(item)}
            </p>
          </div>
          <button
            type="button"
            aria-label="关闭详情"
            onClick={onClose}
            className="flex min-h-9 min-w-9 items-center justify-center rounded-full bg-black/5 text-neutral-600"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="mt-3 flex items-center gap-2 rounded-2xl border border-[#006564]/10 bg-white px-3 py-2">
          <Clock className="h-4 w-4 shrink-0 text-[#006564]" aria-hidden="true" />
          <div className="min-w-0">
            <p className="font-mono-numbers text-sm font-semibold text-[#006564]">
              {formatRange(item.visibleStartUtc, item.visibleEndUtc, timeZone)}
            </p>
            <p className="text-[10px] text-neutral-500">
              时长 {formatDuration(item.durationMinutes)} · {timeZone}
            </p>
          </div>
        </div>

        {item.cropped !== 'none' && item.cropInfo && (
          <p className="mt-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-1.5 text-[10px] text-amber-800">
            原时段 {formatRange(item.cropInfo.originalStartUtc, item.cropInfo.originalEndUtc, timeZone)} ·
            当前可见 {formatRange(item.visibleStartUtc, item.visibleEndUtc, timeZone)}（编辑作用于可见窗口）
          </p>
        )}

        {readOnly ? (
          <p className="mt-3 rounded-xl border border-neutral-200 bg-neutral-100 px-3 py-2 text-[11px] text-neutral-600">
            {item.actual
              ? '历史实际睡眠只读，不能解锁、修改时段或删除。'
              : '外部约束只读，不能解锁、修改时段或删除。'}
          </p>
        ) : (
          <div className="mt-3 space-y-3">
            {canResize ? (
              <form onSubmit={(event) => void handleSave(event)} className="space-y-2">
                <div className="grid grid-cols-2 gap-2">
                  <label className="block text-[11px] text-neutral-600">
                    开始时间
                    <input
                      type="datetime-local"
                      aria-label="开始时间"
                      step={900}
                      value={startValue}
                      onChange={(event) => setStartValue(event.target.value)}
                      className="mt-1 min-h-10 w-full rounded-xl border border-neutral-200 bg-white px-2 text-xs font-mono-numbers text-[#1E2625]"
                    />
                  </label>
                  <label className="block text-[11px] text-neutral-600">
                    结束时间
                    <input
                      type="datetime-local"
                      aria-label="结束时间"
                      step={900}
                      value={endValue}
                      onChange={(event) => setEndValue(event.target.value)}
                      className="mt-1 min-h-10 w-full rounded-xl border border-neutral-200 bg-white px-2 text-xs font-mono-numbers text-[#1E2625]"
                    />
                  </label>
                </div>
                {localError && (
                  <p role="alert" className="text-[11px] text-rose-700">
                    {localError}
                  </p>
                )}
                <button
                  type="submit"
                  disabled={busy}
                  className="min-h-10 w-full rounded-xl bg-[#006564] px-3 text-xs font-semibold text-white disabled:opacity-50"
                >
                  保存时间
                </button>
              </form>
            ) : (
              <p className="rounded-xl border border-neutral-200 bg-neutral-50 px-3 py-2 text-[11px] text-neutral-600">
                睡眠时段由基线/重排生成；可锁定、解锁或删除。
              </p>
            )}

            <div className="grid grid-cols-2 gap-2">
              {canToggleLock && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleToggleLock()}
                  className="flex min-h-10 items-center justify-center gap-1.5 rounded-xl border border-[#006564]/25 bg-white px-3 text-xs font-semibold text-[#006564] disabled:opacity-50"
                >
                  {isLocked ? (
                    <Unlock className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <Lock className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  {isLocked ? '解锁' : '锁定'}
                </button>
              )}
              {canDelete && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleDelete()}
                  className="flex min-h-10 items-center justify-center gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-3 text-xs font-semibold text-rose-700 disabled:opacity-50"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  删除
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
