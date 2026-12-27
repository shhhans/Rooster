import React from 'react'
import { X } from 'lucide-react'
import type {
  ParsedRosterItem,
  RoosterProfile,
  RosterPreview,
  RosterUnresolvedItem,
} from '../api/types'

interface RosterPreviewModalProps {
  preview: RosterPreview
  coverageMonth: string
  previewCoverageMonth: string | null
  onCoverageMonthChange: (value: string) => void
  profile: RoosterProfile
  onGoToSettings: () => void
  onCancel: () => void
  onConfirm: () => void
  importing: boolean
}

function rosterLocalTimes(item: ParsedRosterItem): string[] {
  const times = item.timeline ?? {}
  if (item.event_type === 'flight') {
    const origin = item.raw?.origin ?? item.raw?.origin_airport ?? item.schedule_payload.origin
    const destination =
      item.raw?.destination ?? item.raw?.destination_airport ?? item.schedule_payload.destination
    return [
      `起飞 · ${String(origin ?? '出发地')} · ${times.departure_local ?? '待核对'}（${times.departure_timezone ?? '时区待核对'}）`,
      `到达 · ${String(destination ?? '目的地')} · ${times.arrival_local ?? '待核对'}（${times.arrival_timezone ?? '时区待核对'}）`,
    ]
  }
  return [
    `值勤 · ${times.duty_start_local ?? '待核对'} – ${times.duty_end_local ?? '待核对'}（${times.duty_timezone ?? '时区待核对'}）`,
  ]
}

function unresolvedLabel(item: RosterUnresolvedItem): string {
  if (item.raw?.code === 'G') {
    return `G · ${String(item.raw.date ?? '日期待核对')} · G 标记待核对（不会生成休息或睡眠事件）`
  }
  return item.message
}

export const RosterPreviewModal: React.FC<RosterPreviewModalProps> = ({
  preview,
  coverageMonth,
  previewCoverageMonth,
  onCoverageMonthChange,
  profile,
  onGoToSettings,
  onCancel,
  onConfirm,
  importing,
}) => {
  const warnings = preview.proposal.warnings ?? []
  const unresolvedRoster = preview.proposal.unresolved_items.filter((item) => item.raw?.code !== 'G')
  const restDays = preview.proposal.unresolved_items.filter((item) => item.raw?.code === 'G')
  const monthMatches = !!coverageMonth && previewCoverageMonth === coverageMonth

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="roster-preview-title"
      className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4"
    >
      <div className="w-full max-w-lg max-h-[82vh] overflow-auto rounded-2xl bg-white p-5 shadow-xl">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 id="roster-preview-title" className="font-semibold text-[#006564]">
              班表解析预览
            </h2>
            <p className="text-xs text-neutral-500 mt-1">
              {preview.model ? `解析模型：${preview.model}。` : ''}
              确认后才会录入 Rooster。起降时间按对应机场当地时间展示；空白日不推断为休息或睡眠。
            </p>
          </div>
          <button type="button" onClick={onCancel} aria-label="关闭">
            <X className="w-4 h-4" />
          </button>
        </div>

        {!profile.userId.trim() && (
          <p className="mt-3 text-xs text-amber-800">
            保存前请在设置中填写用户 ID。{' '}
            <button type="button" onClick={onGoToSettings} className="underline">
              前往设置
            </button>
          </p>
        )}
        {!profile.homeTimezone && (
          <p className="mt-2 text-xs text-amber-800">
            未设置居住时区，部分执勤时间可能需要核对。可在用户与睡眠作息中设置时区后重新解析。
          </p>
        )}

        <label className="mt-3 flex flex-col gap-1 text-xs">
          此文件覆盖月份（由您确认）
          <input
            type="month"
            value={coverageMonth}
            onChange={(event) => onCoverageMonthChange(event.target.value)}
            className="rounded-lg border p-2"
          />
        </label>
        {!monthMatches && coverageMonth && (
          <p className="mt-2 text-xs text-amber-800">
            月份已改变；请取消并重新解析，避免日期上下文不一致。
          </p>
        )}

        {warnings.length > 0 && (
          <ul className="my-3 text-xs text-amber-800">
            {warnings.map((warning, index) => (
              <li key={`${warning.code}-${index}`}>
                • {warning.code === 'blank_day' ? `${warning.message}（空白日未指定）` : warning.message}
              </li>
            ))}
          </ul>
        )}

        <div className="my-3 divide-y">
          {preview.proposal.proposed_events.map((item, index) => (
            <div key={`${item.event_type}-${index}`} className="py-2 text-xs">
              <b>
                {item.event_type === 'flight'
                  ? String(item.schedule_payload.flight_id ?? item.raw.flight_number ?? '航班')
                  : String(item.raw.code ?? '值勤')}
              </b>
              <div className="text-neutral-500">
                {item.provenance.quote} · 第 {item.provenance.page} 页
              </div>
              <div className="mt-1 space-y-0.5 text-neutral-700">
                {rosterLocalTimes(item).map((line) => (
                  <p key={line}>{line}</p>
                ))}
              </div>
              <details className="mt-1">
                <summary className="cursor-pointer text-neutral-500">查看原始字段</summary>
                <pre className="mt-1 whitespace-pre-wrap text-[10px] text-neutral-500">
                  {JSON.stringify(
                    { source_payload: item.schedule_payload, local_display: item.timeline },
                    null,
                    2,
                  )}
                </pre>
              </details>
            </div>
          ))}
        </div>

        {restDays.length > 0 && (
          <div className="my-3 rounded-lg bg-emerald-50 p-3 text-xs text-emerald-900">
            <b>班表 G 标记（{restDays.length}）</b>
            {restDays.map((item, index) => (
              <p key={`rest-${index}`} className="mt-1">
                {unresolvedLabel(item)}
              </p>
            ))}
          </div>
        )}
        {unresolvedRoster.length > 0 && (
          <div className="my-3 rounded-lg bg-amber-50 p-3 text-xs text-amber-900">
            <b>待核对内容（{unresolvedRoster.length}）</b>
            {unresolvedRoster.map((item, index) => (
              <p key={`${item.code}-${index}`} className="mt-1">
                {item.message}
                {item.provenance ? ` · ${item.provenance.quote}` : ''}
              </p>
            ))}
          </div>
        )}

        <div className="flex justify-end gap-2">
          <button
            type="button"
            onClick={onCancel}
            className="px-3 py-2 text-xs text-neutral-600"
          >
            取消
          </button>
          <button
            type="button"
            onClick={onConfirm}
            disabled={importing || !monthMatches}
            className="px-3 py-2 rounded-lg bg-[#006564] text-white text-xs disabled:opacity-40"
          >
            {importing ? '正在确认…' : '确认保存班表'}
          </button>
        </div>
      </div>
    </div>
  )
}
