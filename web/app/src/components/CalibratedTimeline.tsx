import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Compass } from 'lucide-react'
import type {
  ActionOutcome,
  TimelineCategory,
  TimelineItem,
  VisualState,
} from '../types/schedule'
import { TinderSwipeCard } from './TinderSwipeCard'
import {
  HOUR_MS,
  HOUR_PIXEL_HEIGHT,
  MIN_STRIP_HEIGHT,
  TOTAL_HOURS,
  formatMonthDay,
  formatRange,
  getZonedParts,
  localDateString,
  parseInstant,
} from '../utils/time'

interface CalibratedTimelineProps {
  items: TimelineItem[]
  selectedCategory: TimelineCategory | 'all'
  originMs: number
  nowMs: number
  focusMs: number
  timeZone: string
  jumpRequest?: number
  onVisibleRangeChange?: (startMs: number, endMs: number) => void
  onLockItem?: (item: TimelineItem) => Promise<ActionOutcome>
  onDeleteItem?: (item: TimelineItem) => Promise<ActionOutcome>
  onDragItem?: (
    item: TimelineItem,
    startUtc: string,
    endUtc: string,
  ) => Promise<ActionOutcome>
  onUnlockItem?: (item: TimelineItem) => Promise<ActionOutcome>
  onOpenDetail?: (item: TimelineItem) => void
}

interface RenderableItem extends TimelineItem {
  topPx: number
  heightPx: number
  ghostTopPx: number | null
  ghostHeightPx: number | null
}

interface CardLayout {
  item: RenderableItem
  top: number
  lane: number
}

const LONG_PRESS_MS = 320
const LONG_PRESS_MOVE_CANCEL_PX = 10

function stripClass(item: TimelineItem): string {
  if (item.actual) return 'strip-fixed-sleep'
  if (item.category === 'duty') return 'strip-duty'
  if (item.category === 'commute') return 'strip-commute'
  if (item.category === 'sleep') {
    if (item.visualState === 'baseline') return 'strip-baseline-sleep'
    if (item.visualState === 'fixed') return 'strip-fixed-sleep'
    return 'strip-flexible-sleep'
  }
  if (item.visualState === 'fixed') return 'strip-fixed-commitment'
  return 'strip-flexible-commitment'
}

function stripColumn(item: TimelineItem): { left: number; width: number } {
  if (item.category === 'duty') return { left: 0, width: 10 }
  if (item.category === 'commute') return { left: 12, width: 10 }
  if (item.category === 'sleep') return { left: 24, width: 12 }
  return { left: 39, width: 12 }
}

function stripZIndex(state: VisualState): number {
  if (state === 'flexible') return 30
  if (state === 'fixed') return 20
  return 10
}

function hapticFeedback() {
  if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
    navigator.vibrate(30)
  }
}

interface TimelineStripProps {
  item: RenderableItem
  timeZone: string
  style: React.CSSProperties
  className: string
  canLongPressUnlock: boolean
  onUnlock: (item: TimelineItem) => void
  onOpenDetail: (item: TimelineItem) => void
}

const TimelineStrip: React.FC<TimelineStripProps> = ({
  item,
  timeZone,
  style,
  className,
  canLongPressUnlock,
  onUnlock,
  onOpenDetail,
}) => {
  const timerRef = useRef<number | null>(null)
  const startRef = useRef<{ x: number; y: number } | null>(null)
  const longPressFiredRef = useRef(false)

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current)
      timerRef.current = null
    }
  }, [])

  useEffect(() => clearTimer, [clearTimer])

  const handlePointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    longPressFiredRef.current = false
    if (!canLongPressUnlock) return
    if (event.pointerType === 'mouse' && event.button !== 0) return
    clearTimer()
    startRef.current = { x: event.clientX, y: event.clientY }
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null
      longPressFiredRef.current = true
      hapticFeedback()
      onUnlock(item)
    }, LONG_PRESS_MS)
  }

  const handlePointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const start = startRef.current
    if (!start) return
    if (
      Math.abs(event.clientX - start.x) > LONG_PRESS_MOVE_CANCEL_PX ||
      Math.abs(event.clientY - start.y) > LONG_PRESS_MOVE_CANCEL_PX
    ) {
      clearTimer()
      startRef.current = null
    }
  }

  const endPointer = () => {
    clearTimer()
    startRef.current = null
  }

  const handlePointerCancel = () => {
    const wasArmed = timerRef.current !== null || startRef.current !== null
    endPointer()
    if (!canLongPressUnlock || !wasArmed) return
    // A cancelled long-press pointer must not fall through as a drawer tap.
    longPressFiredRef.current = true
  }

  const handleClick = () => {
    if (longPressFiredRef.current) {
      longPressFiredRef.current = false
      return
    }
    onOpenDetail(item)
  }

  return (
    <div
      role="button"
      tabIndex={0}
      aria-label={`${item.title} ${formatRange(item.visibleStartUtc, item.visibleEndUtc, timeZone)}${canLongPressUnlock ? ' 长按解锁' : ''}`}
      title={`${item.title} · ${formatRange(item.visibleStartUtc, item.visibleEndUtc, timeZone)}`}
      data-testid={`timeline-strip-${item.id}`}
      data-state={item.visualState}
      data-category={item.category}
      data-kind={item.rawKind}
      data-external={item.external ? 'true' : 'false'}
      data-locked={item.locked ? 'true' : 'false'}
      data-unlockable={item.unlockable ? 'true' : 'false'}
      data-cropped={item.cropped}
      data-long-press-unlockable={canLongPressUnlock ? 'true' : 'false'}
      style={{ ...style, touchAction: 'pan-y' }}
      className={className}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={endPointer}
      onPointerCancel={handlePointerCancel}
      onClick={handleClick}
      onKeyDown={(event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault()
          handleClick()
        }
      }}
      onContextMenu={(event) => {
        if (canLongPressUnlock) event.preventDefault()
      }}
    />
  )
}

export const CalibratedTimeline: React.FC<CalibratedTimelineProps> = ({
  items,
  selectedCategory,
  originMs,
  nowMs,
  focusMs,
  timeZone,
  jumpRequest = 0,
  onVisibleRangeChange,
  onLockItem,
  onDeleteItem,
  onDragItem,
  onUnlockItem,
  onOpenDetail,
}) => {
  const containerRef = useRef<HTMLDivElement>(null)
  const initialized = useRef(false)
  const onRangeRef = useRef(onVisibleRangeChange)
  onRangeRef.current = onVisibleRangeChange

  const [cardBlocked, setCardBlocked] = useState(false)
  const blockCleanupRef = useRef<(() => void) | null>(null)

  useEffect(
    () => () => {
      blockCleanupRef.current?.()
    },
    [],
  )

  const beginUnlockPointerGate = useCallback(() => {
    if (typeof window === 'undefined') return
    blockCleanupRef.current?.()
    setCardBlocked(true)
    const clear = () => {
      setCardBlocked(false)
      window.removeEventListener('pointerup', clear)
      window.removeEventListener('pointercancel', clear)
      blockCleanupRef.current = null
    }
    blockCleanupRef.current = clear
    window.addEventListener('pointerup', clear)
    window.addEventListener('pointercancel', clear)
  }, [])

  const handleUnlock = useCallback(
    (item: TimelineItem) => {
      // Unlock pops the card up while the finger is still down; block drag/swipe
      // on the new card until lift so unlocking never collides with dragging.
      beginUnlockPointerGate()
      void onUnlockItem?.(item)
    },
    [beginUnlockPointerGate, onUnlockItem],
  )

  const noopOutcome = useCallback(async (): Promise<ActionOutcome> => ({ ok: false }), [])
  const lockItem = useCallback(
    (item: TimelineItem) => onLockItem?.(item) ?? noopOutcome(),
    [noopOutcome, onLockItem],
  )
  const deleteItem = useCallback(
    (item: TimelineItem) => onDeleteItem?.(item) ?? noopOutcome(),
    [noopOutcome, onDeleteItem],
  )
  const dragItem = useCallback(
    (item: TimelineItem, startUtc: string, endUtc: string) =>
      onDragItem?.(item, startUtc, endUtc) ?? noopOutcome(),
    [noopOutcome, onDragItem],
  )

  const totalTimelineHeight = TOTAL_HOURS * HOUR_PIXEL_HEIGHT
  const originEndMs = originMs + TOTAL_HOURS * HOUR_MS

  const reportRange = useCallback(() => {
    const el = containerRef.current
    if (!el || el.clientHeight <= 0) return
    const start = originMs + (el.scrollTop / HOUR_PIXEL_HEIGHT) * HOUR_MS
    const end = originMs + ((el.scrollTop + el.clientHeight) / HOUR_PIXEL_HEIGHT) * HOUR_MS
    onRangeRef.current?.(start, end)
  }, [originMs])

  useLayoutEffect(() => {
    const el = containerRef.current
    if (!el) return
    if (!initialized.current) {
      const nowInRange = nowMs >= originMs && nowMs <= originEndMs
      const sameDay = localDateString(nowMs, timeZone) === localDateString(focusMs, timeZone)
      const target = nowInRange && sameDay ? nowMs : focusMs
      const top = ((target - originMs) / HOUR_MS) * HOUR_PIXEL_HEIGHT - 140
      el.scrollTop = Math.max(0, top)
      initialized.current = true
    }
    reportRange()
  }, [originMs, originEndMs, nowMs, focusMs, timeZone, reportRange])

  useEffect(() => {
    if (!jumpRequest) return
    const el = containerRef.current
    if (!el) return
    if (nowMs < originMs || nowMs > originEndMs) return
    el.scrollTop = Math.max(0, ((nowMs - originMs) / HOUR_MS) * HOUR_PIXEL_HEIGHT - 140)
    reportRange()
  }, [jumpRequest, nowMs, originMs, originEndMs, reportRange])

  const hourTicks = useMemo(() => {
    const ticks: Array<{
      hourIndex: number
      timeLabel: string
      dateLabel?: string
    }> = []
    for (let index = 0; index <= TOTAL_HOURS; index += 1) {
      const tickMs = originMs + index * HOUR_MS
      const parts = getZonedParts(tickMs, timeZone)
      ticks.push({
        hourIndex: index,
        timeLabel: `${String(parts.hour).padStart(2, '0')}:00`,
        dateLabel: parts.hour === 0 ? formatMonthDay(tickMs, timeZone) : undefined,
      })
    }
    return ticks
  }, [originMs, timeZone])

  const filteredItems = useMemo(
    () =>
      selectedCategory === 'all'
        ? items
        : items.filter((item) => item.category === selectedCategory),
    [items, selectedCategory],
  )

  const renderableItems = useMemo<RenderableItem[]>(() => {
    const result: RenderableItem[] = []
    for (const item of filteredItems) {
      const visibleStartMs = parseInstant(item.visibleStartUtc, item.timezone)
      const visibleEndMs = parseInstant(item.visibleEndUtc, item.timezone)
      if (visibleStartMs === null || visibleEndMs === null || visibleEndMs <= visibleStartMs) continue
      if (visibleEndMs <= originMs || visibleStartMs >= originEndMs) continue
      const topPx = ((visibleStartMs - originMs) / HOUR_MS) * HOUR_PIXEL_HEIGHT
      const heightPx = Math.max(
        MIN_STRIP_HEIGHT,
        (item.durationMinutes / 60) * HOUR_PIXEL_HEIGHT,
      )
      let ghostTopPx: number | null = null
      let ghostHeightPx: number | null = null
      if (item.cropInfo?.hiddenStartUtc && item.cropInfo.hiddenEndUtc) {
        const hiddenStart = parseInstant(item.cropInfo.hiddenStartUtc, item.timezone)
        const hiddenEnd = parseInstant(item.cropInfo.hiddenEndUtc, item.timezone)
        if (hiddenStart !== null && hiddenEnd !== null && hiddenEnd > hiddenStart) {
          ghostTopPx = ((hiddenStart - originMs) / HOUR_MS) * HOUR_PIXEL_HEIGHT
          ghostHeightPx = Math.max(
            MIN_STRIP_HEIGHT,
            ((hiddenEnd - hiddenStart) / HOUR_MS) * HOUR_PIXEL_HEIGHT,
          )
        }
      }
      result.push({ ...item, topPx, heightPx, ghostTopPx, ghostHeightPx })
    }
    return result
  }, [filteredItems, originMs, originEndMs])

  const cardLayouts = useMemo<CardLayout[]>(() => {
    const laneEnds: number[] = []
    const cards: CardLayout[] = []
    for (const item of renderableItems) {
      if (item.visualState !== 'flexible') continue
      const top = Math.max(0, item.topPx) + 2
      let lane = laneEnds.findIndex((end) => top >= end + 8)
      if (lane === -1) {
        lane = laneEnds.length
        laneEnds.push(0)
      }
      laneEnds[lane] = top + 128
      cards.push({ item, top, lane })
    }
    return cards
  }, [renderableItems])

  const nowY = ((nowMs - originMs) / HOUR_MS) * HOUR_PIXEL_HEIGHT
  const nowParts = getZonedParts(nowMs, timeZone)
  const nowLabel = `${String(nowParts.hour).padStart(2, '0')}:${String(nowParts.minute).padStart(2, '0')} 现在`

  const handleScroll = () => {
    reportRange()
  }

  return (
    <div className="relative w-full h-full flex flex-col bg-[#F8F7F4] select-none">
      <div className="px-3 sm:px-4 py-1.5 border-b border-[#006564]/10 bg-white/75 backdrop-blur-md z-30 max-w-lg mx-auto w-full flex items-center justify-between gap-2 text-[11px] text-[#006564]">
        <div className="flex items-center gap-1.5 font-medium truncate">
          <Compass className="w-3.5 h-3.5 text-[#C5A059] shrink-0" />
          <span className="truncate">固定承诺 · 基线睡眠 · 可调整安排</span>
        </div>
        <span className="text-[10px] font-mono-numbers text-neutral-400 shrink-0">168h 时间轴</span>
      </div>

      <div
        ref={containerRef}
        onScroll={handleScroll}
        data-testid="calibrated-timeline"
        className="relative flex-1 w-full overflow-y-auto overflow-x-hidden"
      >
        <div
          className="relative mx-auto max-w-lg px-2 sm:px-4"
          style={{ height: `${totalTimelineHeight + 100}px` }}
        >
          {/* Left calibrated hour axis */}
          <div className="absolute left-0 top-0 bottom-0 w-11 pointer-events-none">
            {hourTicks.map((tick) => {
              const y = tick.hourIndex * HOUR_PIXEL_HEIGHT
              return (
                <React.Fragment key={tick.hourIndex}>
                  <div
                    style={{ top: `${y}px` }}
                    className="absolute left-0 right-0 flex items-center gap-1"
                  >
                    <span className="text-[10px] font-mono-numbers text-neutral-400 font-medium">
                      {tick.timeLabel}
                    </span>
                    <div className="h-px w-2 bg-neutral-300" />
                  </div>
                  {tick.dateLabel && (
                    <div
                      style={{ top: `${y - 12}px` }}
                      className="absolute left-0 text-[9px] font-semibold text-[#006564] tracking-wider"
                    >
                      {tick.dateLabel}
                    </div>
                  )}
                  {tick.hourIndex < TOTAL_HOURS && (
                    <div
                      style={{ top: `${y + HOUR_PIXEL_HEIGHT / 2}px` }}
                      className="absolute right-0 flex items-center"
                    >
                      <div className="h-px w-1 bg-neutral-200" />
                    </div>
                  )}
                </React.Fragment>
              )
            })}
          </div>

          {/* Slim vertical strip rail: time occupation encoded in top + height */}
          <div
            data-testid="strip-rail"
            className="absolute left-11 top-0 bottom-0 w-16 rounded-full bg-neutral-200/25"
          >
            {renderableItems.map((item) => {
              const column = stripColumn(item)
              const canLongPressUnlock =
                item.visualState === 'fixed' &&
                item.unlockable &&
                !item.external &&
                !item.actual &&
                (item.category === 'commitment' || item.category === 'sleep')
              return (
                <React.Fragment key={item.id}>
                  {item.ghostTopPx !== null && item.ghostHeightPx !== null && (
                    <div
                      data-testid={`timeline-strip-ghost-${item.id}`}
                      data-state="cropped"
                      data-crop-side={item.cropped}
                      aria-hidden="true"
                      style={{
                        top: `${item.ghostTopPx}px`,
                        height: `${item.ghostHeightPx}px`,
                        left: `${column.left}px`,
                        width: `${column.width}px`,
                        zIndex: 5,
                      }}
                      className="absolute rounded-full strip-cropped-ghost"
                    />
                  )}
                  <TimelineStrip
                    item={item}
                    timeZone={timeZone}
                    style={{
                      top: `${item.topPx}px`,
                      height: `${item.heightPx}px`,
                      left: `${column.left}px`,
                      width: `${column.width}px`,
                      zIndex: stripZIndex(item.visualState),
                    }}
                    className={`absolute rounded-full timeline-strip cursor-pointer ${stripClass(item)}`}
                    canLongPressUnlock={canLongPressUnlock}
                    onUnlock={handleUnlock}
                    onOpenDetail={onOpenDetail ?? (() => {})}
                  />
                </React.Fragment>
              )
            })}
          </div>

          {/* Real-time NOW indicator */}
          {nowY >= 0 && nowY <= totalTimelineHeight && (
            <div
              style={{ top: `${nowY}px` }}
              className="absolute left-0 right-0 z-40 pointer-events-none flex items-center gap-1.5"
            >
              <div className="px-2 py-0.5 rounded-full bg-[#006564] text-white text-[9px] font-mono-numbers font-medium flex items-center gap-1 shadow-md">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-300" />
                <span>{nowLabel}</span>
              </div>
              <div className="h-0.5 flex-1 bg-gradient-to-r from-[#006564] via-[#006564]/50 to-transparent" />
            </div>
          )}

          {/* Floating card slots for Flexible items only */}
          <div className="absolute left-[112px] right-1 top-0 bottom-0 overflow-hidden pointer-events-none">
            {cardLayouts.map(({ item, top, lane }) => (
              <TinderSwipeCard
                key={`card-${item.id}`}
                item={item}
                timeZone={timeZone}
                topPx={top}
                lane={lane}
                blocked={cardBlocked}
                onSwipeRight={lockItem}
                onSwipeLeft={deleteItem}
                onDrag={dragItem}
                onOpenDetail={onOpenDetail}
              />
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
