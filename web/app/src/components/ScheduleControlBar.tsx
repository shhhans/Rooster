import React from 'react'
import { AlertTriangle, Loader2, Moon, Send } from 'lucide-react'

export interface ScheduleControlBarProps {
  nlMessage: string
  onNlMessageChange: (value: string) => void
  onSubmitNl: () => void
  nlBusy: boolean
  nlError: string | null
  pendingSegmentCount: number
  onReplan: () => void
  replanBusy: boolean
  replanError: string | null
}

export const ScheduleControlBar: React.FC<ScheduleControlBarProps> = ({
  nlMessage,
  onNlMessageChange,
  onSubmitNl,
  nlBusy,
  nlError,
  pendingSegmentCount,
  onReplan,
  replanBusy,
  replanError,
}) => {
  const showReplan = pendingSegmentCount > 0
  return (
    <div
      data-testid="schedule-control-bar"
      className="relative z-40 w-full border-t border-[#006564]/15 bg-[#FBFAF7]/95 backdrop-blur-md shadow-[0_-8px_24px_rgba(0,0,0,0.06)]"
    >
      <div className="mx-auto flex w-full max-w-lg flex-col gap-2 px-3 py-2">
        {nlError && (
          <p
            role="alert"
            data-testid="nl-error"
            className="flex items-start gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-[11px] leading-snug text-rose-700"
          >
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{nlError}</span>
          </p>
        )}
        {replanError && (
          <p
            role="alert"
            data-testid="replan-error"
            className="flex items-start gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-[11px] leading-snug text-rose-700"
          >
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{replanError}</span>
          </p>
        )}

        {showReplan && (
          <button
            type="button"
            data-testid="replan-sleep-button"
            aria-label="重排睡眠"
            disabled={replanBusy}
            onClick={onReplan}
            className="flex min-h-9 w-full items-center justify-center gap-1.5 rounded-full border border-[#006564]/30 bg-[#006564] px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition-colors disabled:opacity-60"
          >
            {replanBusy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Moon className="h-3.5 w-3.5 text-[#C5A059]" aria-hidden="true" />
            )}
            <span>
              {replanBusy ? '正在重排睡眠…' : `重排睡眠 · ${pendingSegmentCount} 段`}
            </span>
          </button>
        )}

        <form
          onSubmit={(event) => {
            event.preventDefault()
            onSubmitNl()
          }}
          className="flex items-center gap-2"
        >
          <input
            type="text"
            aria-label="自然语言排程输入"
            data-testid="nl-input"
            value={nlMessage}
            disabled={nlBusy}
            onChange={(event) => onNlMessageChange(event.target.value)}
            placeholder="说一句安排，例如：明天下午两点到六点找个时间健身"
            className="min-h-10 min-w-0 flex-1 rounded-full border border-neutral-200 bg-white px-3.5 text-xs text-[#1E2625] shadow-inner outline-none placeholder:text-neutral-400 focus:border-[#006564]/50 disabled:opacity-60"
          />
          <button
            type="submit"
            aria-label="发送排程"
            disabled={nlBusy || !nlMessage.trim()}
            className="flex min-h-10 shrink-0 items-center justify-center gap-1 rounded-full bg-[#006564] px-3.5 text-xs font-semibold text-white shadow-sm transition-colors disabled:opacity-45"
          >
            {nlBusy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Send className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>{nlBusy ? '排程中…' : '发送'}</span>
          </button>
        </form>
        {nlBusy && (
          <p
            role="status"
            data-testid="nl-loading"
            className="text-[11px] text-neutral-500"
          >
            正在解析并排程…
          </p>
        )}
      </div>
    </div>
  )
}
