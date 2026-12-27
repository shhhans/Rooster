import { useEffect, useState } from 'react'
import { Check, FileText, LoaderCircle, X } from 'lucide-react'
import type { RosterParseStage, RosterParsingState } from '../api/types'

export type { RosterParsingState } from '../api/types'

const STAGES: Array<[RosterParseStage, string]> = [
  ['uploading', '提交文件'],
  ['validating', '校验文件'],
  ['rendering', '准备页面'],
  ['recognizing', '识别班表'],
  ['normalizing', '整理结果'],
]

export function RosterParsingStatus({
  state,
  onDismiss,
}: {
  state: RosterParsingState
  onDismiss: () => void
}) {
  const [now, setNow] = useState(Date.now)
  useEffect(() => {
    if (state.error) return
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [state.startedAt, state.error])

  const elapsed = Math.max(0, Math.floor(((state.endedAt ?? now) - state.startedAt) / 1000))
  const current = Math.max(
    0,
    STAGES.findIndex(([stage]) => stage === state.stage),
  )
  return (
    <section
      aria-label="班表解析进度"
      aria-busy={!state.error}
      className="mx-auto w-full max-w-lg shrink-0 px-3 py-3"
    >
      <div
        className={`rounded-xl border p-3 ${
          state.error ? 'border-rose-200 bg-rose-50' : 'border-[#006564]/20 bg-white'
        }`}
      >
        <div className="flex items-start gap-2">
          <FileText className="mt-0.5 h-4 w-4 shrink-0 text-[#006564]" aria-hidden="true" />
          <div className="min-w-0 flex-1">
            <p className="text-xs font-medium text-[#006564]">
              {state.error ? '班表解析未完成' : '正在解析班表'}
            </p>
            <p className="mt-0.5 truncate text-[11px] text-neutral-500" title={state.filename}>
              {state.filename}
            </p>
          </div>
          <span className="whitespace-nowrap text-[11px] text-neutral-500">
            已等待 {elapsed} 秒
          </span>
          {state.error && (
            <button
              type="button"
              onClick={onDismiss}
              aria-label="关闭解析提示"
              className="-mt-1 inline-flex min-h-8 min-w-8 items-center justify-center"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
        <p
          role={state.error ? 'alert' : 'status'}
          aria-live="polite"
          className={`mt-3 flex items-center gap-2 text-xs ${
            state.error ? 'text-rose-800' : 'text-[#006564]'
          }`}
        >
          {!state.error && (
            <LoaderCircle
              className="h-3.5 w-3.5 shrink-0 animate-spin motion-reduce:animate-none"
              aria-hidden="true"
            />
          )}
          {state.error ??
            `${STAGES[current][1]}${
              state.stage === 'recognizing' && state.pages ? ` · ${state.pages} 页` : ''
            }`}
        </p>
        {!state.error && (
          <>
            <ol className="mt-3 flex gap-1" aria-label="解析阶段">
              {STAGES.map(([stage, label], index) => (
                <li
                  key={stage}
                  aria-current={index === current ? 'step' : undefined}
                  className="flex-1 text-center"
                >
                  <div
                    className={`h-1 rounded-full ${index <= current ? 'bg-[#006564]' : 'bg-neutral-200'}`}
                  />
                  <span
                    className={`mt-1 inline-flex items-center gap-0.5 text-[10px] ${
                      index <= current ? 'text-[#006564]' : 'text-neutral-400'
                    }`}
                  >
                    {index < current && <Check className="h-2.5 w-2.5" aria-hidden="true" />}
                    {label}
                  </span>
                </li>
              ))}
            </ol>
            <p className="mt-2 text-[11px] leading-relaxed text-neutral-500">
              {state.stage === 'recognizing'
                ? '模型正在读取班表，完成后会自动打开预览。识别耗时不固定，请保持页面打开。'
                : '阶段由实际处理状态更新，完成后仍需您核对并确认导入。'}
            </p>
          </>
        )}
      </div>
    </section>
  )
}
