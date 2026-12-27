export type TimelineCategory = 'duty' | 'commute' | 'sleep' | 'commitment'

export type VisualState = 'fixed' | 'baseline' | 'flexible'

export type CropSide = 'none' | 'left' | 'right'

export interface CropInfo {
  originalStartUtc: string
  originalEndUtc: string
  hiddenStartUtc: string | null
  hiddenEndUtc: string | null
}

export interface TimelineItem {
  id: string
  eventId: string
  category: TimelineCategory
  rawKind: 'duty' | 'flight' | 'commute' | 'sleep' | 'commitment' | 'other'
  kindLabel: string
  title: string
  subtitle: string
  startUtc: string
  endUtc: string
  visibleStartUtc: string
  visibleEndUtc: string
  durationMinutes: number
  visualState: VisualState
  external: boolean
  unlockable: boolean
  locked: boolean
  cropped: CropSide
  cropInfo?: CropInfo
  source: string
  timezone: string
  role?: string
  actual?: boolean
}

export interface RenderableTimelineItem extends TimelineItem {
  topPx: number
  heightPx: number
  visible: boolean
}

export interface ActionOutcome {
  ok: boolean
}
