import React from 'react'
import { CalendarDays, Menu, ScrollText } from 'lucide-react'

interface MobileHeaderProps {
  dateLabel: string
  onOpenMenu: () => void
  onJumpToNow: () => void
}

export const MobileHeader: React.FC<MobileHeaderProps> = ({
  dateLabel,
  onOpenMenu,
  onJumpToNow,
}) => (
  <header className="sticky top-0 z-40 w-full glass-panel border-b border-[#006564]/10">
    <div className="max-w-5xl mx-auto px-3 max-[400px]:px-2 sm:px-6 py-2.5 flex items-center justify-between gap-2 max-[400px]:gap-1">
      <div className="flex items-center gap-2 min-w-0">
        <div className="w-8 h-8 shrink-0 rounded-full bg-[#006564] text-white flex items-center justify-center">
          <svg
            viewBox="0 0 24 24"
            fill="none"
            className="w-4 h-4"
            stroke="currentColor"
            strokeWidth="2"
            aria-hidden="true"
          >
            <path
              d="M4 16C9 14 15 11 20 5C17 11 12 17 6 18C4 18 3 17 4 16Z"
              fill="currentColor"
              fillOpacity="0.25"
            />
            <path d="M4 16C9 14 15 11 20 5" strokeLinecap="round" />
          </svg>
        </div>
        <div className="min-w-0">
          <h1 className="whitespace-nowrap text-sm max-[400px]:text-xs font-bold text-[#006564] tracking-tight leading-tight">
            Rooster
          </h1>
          <p className="text-[10px] text-neutral-500 max-[360px]:hidden">{dateLabel}</p>
        </div>
      </div>

      <nav
        aria-label="主要视图"
        className="flex shrink-0 items-center gap-1 max-[400px]:gap-0 rounded-full bg-black/[0.035] p-1 max-[400px]:p-0.5"
      >
        <span
          aria-current="page"
          className="min-h-9 max-[360px]:min-h-10 rounded-full px-3 max-[400px]:px-2 text-xs inline-flex items-center gap-1.5 max-[360px]:gap-0 bg-white text-[#006564] shadow-sm"
        >
          <ScrollText className="w-3.5 h-3.5" />
          <span className="max-[360px]:sr-only">时间轴</span>
        </span>
        <button
          type="button"
          onClick={onJumpToNow}
          className="min-h-9 max-[360px]:min-h-10 rounded-full px-3 max-[400px]:px-2 text-xs inline-flex items-center gap-1.5 max-[360px]:gap-0 text-neutral-600 hover:bg-white/70 transition-colors"
        >
          <CalendarDays className="w-3.5 h-3.5" />
          <span className="max-[360px]:sr-only">回到现在</span>
        </button>
      </nav>

      <button
        type="button"
        onClick={onOpenMenu}
        aria-label="打开菜单"
        className="min-w-10 min-h-10 shrink-0 rounded-xl inline-flex items-center justify-center text-[#006564] hover:bg-[#006564]/8 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006564]"
      >
        <Menu className="w-5 h-5" />
        <span className="sr-only">菜单</span>
      </button>
    </div>
  </header>
)
