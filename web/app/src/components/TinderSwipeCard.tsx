import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  BriefcaseBusiness,
  Clock,
  GripHorizontal,
  Moon,
  Plane,
  Trash2,
  Lock,
} from 'lucide-react'
import type { ActionOutcome, TimelineItem } from '../types/schedule'
import {
  HOUR_PIXEL_HEIGHT,
  formatDuration,
  formatRange,
  parseInstant,
  toIso,
} from '../utils/time'

export interface TinderSwipeCardProps {
  item: TimelineItem
  timeZone: string
  topPx: number
  lane: number
  blocked?: boolean
  onSwipeRight: (item: TimelineItem) => Promise<ActionOutcome>
  onSwipeLeft: (item: TimelineItem) => Promise<ActionOutcome>
  onDrag: (item: TimelineItem, newStartUtc: string, newEndUtc: string) => Promise<ActionOutcome>
  onOpenDetail?: (item: TimelineItem) => void
}

interface GestureState {
  mode: 'swipe' | 'drag'
  startX: number
  startY: number
  axis: null | 'x' | 'y' | 'scroll'
  pointerId?: number
}

const AXIS_LOCK_PX = 8
const SWIPE_COMMIT_PX = 80
const PIXELS_PER_15_MIN = HOUR_PIXEL_HEIGHT / 4

function cardTone(item: TimelineItem): { icon: string; border: string; badge: string } {
  if (item.category === 'sleep') {
    return {
      icon: 'bg-[#0891B2]/10 text-[#0E7490]',
      border: 'border-[#0891B2]/30',
      badge: 'bg-[#0891B2]/10 text-[#0E7490]',
    }
  }
  return {
    icon: 'bg-[#C5A059]/15 text-[#8A5A10]',
    border: 'border-[#C5A059]/40',
    badge: 'bg-[#C5A059]/15 text-[#8A5A10]',
  }
}

function CardIcon({ item }: { item: TimelineItem }) {
  if (item.category === 'sleep') return <Moon className="h-4 w-4" aria-hidden="true" />
  if (item.rawKind === 'flight') return <Plane className="h-4 w-4" aria-hidden="true" />
  if (item.rawKind === 'duty') return <BriefcaseBusiness className="h-4 w-4" aria-hidden="true" />
  return <Clock className="h-4 w-4" aria-hidden="true" />
}

export const TinderSwipeCard: React.FC<TinderSwipeCardProps> = ({
  item,
  timeZone,
  topPx,
  lane,
  blocked = false,
  onSwipeRight,
  onSwipeLeft,
  onDrag,
  onOpenDetail,
}) => {
  const [dragX, setDragX] = useState(0)
  const [dragY, setDragY] = useState(0)
  const [shiftMinutes, setShiftMinutes] = useState(0)
  const [swiping, setSwiping] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [flyingOut, setFlyingOut] = useState<'right' | 'left' | null>(null)
  const [pending, setPending] = useState(false)

  const gestureRef = useRef<GestureState | null>(null)
  const dragXRef = useRef(0)
  const dragYRef = useRef(0)
  const shiftRef = useRef(0)
  const suppressClickRef = useRef(false)
  const mountedRef = useRef(true)

  useEffect(
    () => () => {
      mountedRef.current = false
    },
    [],
  )

  const resetVisual = useCallback(() => {
    dragXRef.current = 0
    dragYRef.current = 0
    shiftRef.current = 0
    setDragX(0)
    setDragY(0)
    setShiftMinutes(0)
    setSwiping(false)
    setDragging(false)
  }, [])

  const commitSwipe = useCallback(
    async (direction: 'right' | 'left') => {
      setPending(true)
      setFlyingOut(direction)
      suppressClickRef.current = true
      try {
        const outcome =
          direction === 'right' ? await onSwipeRight(item) : await onSwipeLeft(item)
        if (!outcome.ok && mountedRef.current) {
          setFlyingOut(null)
          resetVisual()
        }
      } catch {
        if (mountedRef.current) {
          setFlyingOut(null)
          resetVisual()
        }
      } finally {
        if (mountedRef.current) setPending(false)
      }
    },
    [item, onSwipeLeft, onSwipeRight, resetVisual],
  )

  const handleCardPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (blocked || pending || flyingOut) return
    const target = event.target as HTMLElement | null
    if (target?.closest('[data-drag-handle]') || target?.closest('button')) return
    suppressClickRef.current = false
    gestureRef.current = {
      mode: 'swipe',
      startX: event.clientX,
      startY: event.clientY,
      axis: null,
      pointerId: event.pointerId,
    }
    dragXRef.current = 0
    dragYRef.current = 0
    shiftRef.current = 0
    setDragX(0)
    setDragY(0)
    setShiftMinutes(0)
    setSwiping(false)
  }

  const handleCardPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const gesture = gestureRef.current
    if (!gesture || gesture.mode !== 'swipe' || pending || flyingOut) return
    const dx = event.clientX - gesture.startX
    const dy = event.clientY - gesture.startY
    if (gesture.axis === null) {
      if (Math.abs(dx) < AXIS_LOCK_PX && Math.abs(dy) < AXIS_LOCK_PX) return
      if (Math.abs(dx) > Math.abs(dy) * 1.2) {
        // Horizontal gesture is locked as a card swipe.
        gesture.axis = 'x'
        setSwiping(true)
      } else {
        // Vertical movement belongs to the timeline scroll; release the card.
        gesture.axis = 'scroll'
        setSwiping(false)
        return
      }
    }
    if (gesture.axis !== 'x') return
    if (typeof event.preventDefault === 'function') event.preventDefault()
    dragXRef.current = dx
    setDragX(dx)
    suppressClickRef.current = true
  }

  const finishSwipe = (cancelled: boolean) => {
    const gesture = gestureRef.current
    if (!gesture || gesture.mode !== 'swipe') return
    gestureRef.current = null
    const dx = dragXRef.current
    if (cancelled) {
      // pointercancel (notifications, scroll takeover, etc.) must never write.
      resetVisual()
      return
    }
    setSwiping(false)
    if (dx >= SWIPE_COMMIT_PX) {
      void commitSwipe('right')
    } else if (dx <= -SWIPE_COMMIT_PX) {
      void commitSwipe('left')
    } else {
      resetVisual()
    }
  }

  const handleCardPointerUp = () => finishSwipe(false)

  const handleCardPointerCancel = (event: React.PointerEvent<HTMLDivElement>) => {
    event.stopPropagation()
    finishSwipe(true)
  }

  const handleCardClick = () => {
    if (suppressClickRef.current || flyingOut || pending) return
    onOpenDetail?.(item)
  }

  const handleDragPointerDown = (event: React.PointerEvent<HTMLElement>) => {
    if (blocked || pending || flyingOut) return
    event.stopPropagation()
    if (typeof event.preventDefault === 'function') event.preventDefault()
    suppressClickRef.current = true
    gestureRef.current = {
      mode: 'drag',
      startX: event.clientX,
      startY: event.clientY,
      axis: 'y',
      pointerId: event.pointerId,
    }
    dragXRef.current = 0
    dragYRef.current = 0
    shiftRef.current = 0
    setDragX(0)
    setDragY(0)
    setShiftMinutes(0)
    setDragging(true)
  }

  const handleDragPointerMove = (event: React.PointerEvent<HTMLElement>) => {
    const gesture = gestureRef.current
    if (!gesture || gesture.mode !== 'drag' || pending || flyingOut) return
    event.stopPropagation()
    if (typeof event.preventDefault === 'function') event.preventDefault()
    const dy = event.clientY - gesture.startY
    const snapped = Math.round(dy / PIXELS_PER_15_MIN) * 15
    dragYRef.current = dy
    shiftRef.current = snapped
    setDragY(dy)
    setShiftMinutes(snapped)
  }

  const finishDrag = (cancelled: boolean) => {
    const gesture = gestureRef.current
    if (!gesture || gesture.mode !== 'drag') return
    gestureRef.current = null
    const shift = shiftRef.current
    setDragging(false)
    if (cancelled || shift === 0) {
      resetVisual()
      return
    }
    const baseStartMs = parseInstant(item.visibleStartUtc, item.timezone)
    const baseEndMs = parseInstant(item.visibleEndUtc, item.timezone)
    if (baseStartMs === null || baseEndMs === null) {
      resetVisual()
      return
    }
    const deltaMs = shift * 60_000
    const newStartUtc = toIso(baseStartMs + deltaMs)
    const newEndUtc = toIso(baseEndMs + deltaMs)
    setPending(true)
    void (async () => {
      try {
        const outcome = await onDrag(item, newStartUtc, newEndUtc)
        if (mountedRef.current) {
          if (!outcome.ok) resetVisual()
          else resetVisual()
        }
      } catch {
        if (mountedRef.current) resetVisual()
      } finally {
        if (mountedRef.current) setPending(false)
      }
    })()
  }

  const handleDragPointerUp = (event: React.PointerEvent<HTMLElement>) => {
    event.stopPropagation()
    finishDrag(false)
  }

  const handleDragPointerCancel = (event: React.PointerEvent<HTMLElement>) => {
    event.stopPropagation()
    finishDrag(true)
  }

  const baseStartMs = parseInstant(item.visibleStartUtc, item.timezone)
  const baseEndMs = parseInstant(item.visibleEndUtc, item.timezone)
  const shiftMs = shiftMinutes * 60_000
  const effectiveStartUtc =
    baseStartMs !== null && shiftMs !== 0
      ? toIso(baseStartMs + shiftMs)
      : item.visibleStartUtc
  const effectiveEndUtc =
    baseEndMs !== null && shiftMs !== 0 ? toIso(baseEndMs + shiftMs) : item.visibleEndUtc
  const effectiveDurationMinutes =
    baseStartMs !== null && baseEndMs !== null
      ? (baseEndMs - baseStartMs) / 60_000
      : item.durationMinutes

  const rotationDeg = dragX * 0.06
  const acceptOpacity = Math.min(1, Math.max(0, (dragX - 24) / 56))
  const rejectOpacity = Math.min(1, Math.max(0, (-dragX - 24) / 56))

  const transform = flyingOut
    ? `translate3d(${flyingOut === 'right' ? '120%' : '-120%'}, 0, 0) scale(0.96)`
    : `translate3d(${dragX}px, ${dragY}px, 0) rotate(${rotationDeg}deg)${
        dragging ? ' scale(1.03)' : ''
      }`
  const transition =
    dragging || swiping
      ? 'none'
      : 'transform 0.22s cubic-bezier(0.16, 1, 0.3, 1), opacity 0.2s ease'

  const tone = cardTone(item)

  return (
    <div
      data-testid={`flexible-card-${item.id}`}
      data-state="flexible"
      data-category={item.category}
      data-kind={item.rawKind}
      data-cropped={item.cropped}
      data-swiping={swiping ? 'true' : 'false'}
      data-dragging={dragging ? 'true' : 'false'}
      data-flying-out={flyingOut ? 'true' : 'false'}
      data-blocked={blocked ? 'true' : 'false'}
      role="group"
      aria-label={`可调整 ${item.title} ${formatRange(item.visibleStartUtc, item.visibleEndUtc, timeZone)}`}
      onPointerDown={handleCardPointerDown}
      onPointerMove={handleCardPointerMove}
      onPointerUp={handleCardPointerUp}
      onPointerCancel={handleCardPointerCancel}
      onClick={handleCardClick}
      style={{
        top: `${topPx}px`,
        marginLeft: `${Math.min(lane, 2) * 14}px`,
        transform,
        opacity: flyingOut ? 0 : 1,
        transition,
        touchAction: 'pan-y',
      }}
      className={`glass-card-elevated pointer-events-auto absolute inset-x-0 rounded-2xl border ${tone.border} p-2.5 select-none`}
    >
      <div
        style={{ opacity: acceptOpacity }}
        className="pointer-events-none absolute left-2 top-2 z-30 -rotate-12 rounded-lg border-2 border-emerald-600 bg-white/90 px-2 py-0.5 text-[10px] font-bold tracking-wider text-emerald-700 uppercase shadow-sm"
      >
        锁定 LOCK
      </div>
      <div
        style={{ opacity: rejectOpacity }}
        className="pointer-events-none absolute right-2 top-2 z-30 rotate-12 rounded-lg border-2 border-rose-600 bg-white/90 px-2 py-0.5 text-[10px] font-bold tracking-wider text-rose-700 uppercase shadow-sm"
      >
        删除 DELETE
      </div>

      {dragging && (
        <div className="pointer-events-none absolute -top-3 left-1/2 z-40 flex -translate-x-1/2 items-center gap-1.5 whitespace-nowrap rounded-full bg-[#006564] px-3 py-0.5 font-mono-numbers text-[10px] text-white shadow-lg">
          <Clock className="h-3 w-3 text-[#C5A059]" aria-hidden="true" />
          <span>
            {formatRange(effectiveStartUtc, effectiveEndUtc, timeZone)}
          </span>
          {shiftMinutes !== 0 && (
            <span className="text-emerald-200">
              ({shiftMinutes > 0 ? '+' : ''}
              {shiftMinutes}m)
            </span>
          )}
        </div>
      )}

      <div className="flex items-start gap-2">
        <div className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-xl ${tone.icon}`}>
          <CardIcon item={item} />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5">
            <p className="truncate text-xs font-semibold text-[#1E2625]">{item.title}</p>
            <span
              className={`shrink-0 rounded-full px-1.5 py-0.5 text-[9px] font-medium ${tone.badge}`}
            >
              Flexible
            </span>
          </div>
          <p className="mt-0.5 text-[11px] font-mono-numbers text-[#006564]">
            {formatRange(effectiveStartUtc, effectiveEndUtc, timeZone)} ·{' '}
            {formatDuration(effectiveDurationMinutes)}
          </p>
          {item.cropped !== 'none' && item.cropInfo && (
            <p
              data-testid={`crop-info-${item.id}`}
              className="mt-1 text-[10px] leading-snug text-amber-800"
            >
              原 {formatRange(item.cropInfo.originalStartUtc, item.cropInfo.originalEndUtc, timeZone)} ·
              可见 {formatRange(item.visibleStartUtc, item.visibleEndUtc, timeZone)}
            </p>
          )}
          <p className="mt-0.5 truncate text-[10px] text-neutral-500">
            {item.kindLabel} · 左滑删除 · 右滑锁定 · 点按详情
          </p>
        </div>
      </div>

      <div className="mt-2 flex items-center justify-between gap-2 border-t border-black/5 pt-1.5">
        <span className="flex items-center gap-1 text-[9px] text-neutral-400">
          <Trash2 className="h-3 w-3" aria-hidden="true" />
          左滑删除
        </span>
        <button
          type="button"
          data-testid={`card-drag-handle-${item.id}`}
          data-drag-handle="true"
          aria-label="拖动调整时间"
          onPointerDown={handleDragPointerDown}
          onPointerMove={handleDragPointerMove}
          onPointerUp={handleDragPointerUp}
          onPointerCancel={handleDragPointerCancel}
          onClick={(event) => event.stopPropagation()}
          style={{ touchAction: 'none' }}
          className="flex min-h-7 flex-1 touch-none cursor-grab items-center justify-center gap-1 rounded-full border border-[#006564]/15 bg-white/70 px-2 py-1 text-[9px] font-medium text-[#006564] active:cursor-grabbing"
        >
          <GripHorizontal className="h-3 w-3" aria-hidden="true" />
          拖动调整时间
        </button>
        <span className="flex items-center gap-1 text-[9px] text-emerald-700">
          <Lock className="h-3 w-3" aria-hidden="true" />
          右滑锁定
        </span>
      </div>
    </div>
  )
}
