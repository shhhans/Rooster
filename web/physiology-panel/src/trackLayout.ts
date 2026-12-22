/**
 * Shared Track 1–5 layout contract and pure curve helpers.
 *
 * Pixel-level cross-track alignment (Issue #32): every track SVG uses the
 * exact same viewBox width, left label gutter and plot width, so the shared
 * 15-min lattice maps to identical on-screen X positions in Track 1–5. The
 * only per-track freedom is vertical (band heights).
 */
import type { PanelGrid, PanelGridMeta, PanelState } from './types'

export const LABEL_W = 150
export const PLOT_W = 1100
export const TRACK_WIDTH = LABEL_W + PLOT_W

/** Shared linear X scale over the visible offset-hour domain. */
export interface XScale {
  domainStart: number
  domainEnd: number
  pxPerHour: number
  x: (offsetHours: number) => number
}

export function makeXScale(domainStart: number, domainEnd: number): XScale {
  const pxPerHour = PLOT_W / (domainEnd - domainStart)
  return {
    domainStart,
    domainEnd,
    pxPerHour,
    x: (offsetHours) => LABEL_W + (offsetHours - domainStart) * pxPerHour,
  }
}

export function gridStepHours(meta: PanelGridMeta): number {
  return meta.step_minutes / 60
}

/** First/last visible lattice index for the current domain (tail on/off). */
export function visibleIndexRange(
  grid: PanelGrid,
  meta: PanelGridMeta,
  tailOn: boolean,
): { startIdx: number; endIdx: number } {
  const last = tailOn ? grid.point_count - 1 : meta.horizon_end_index
  return { startIdx: 0, endIdx: Math.min(last, grid.point_count - 1) }
}

/** Offset hours of lattice index `index` (uniform grid anchored at t0 − 48 h). */
export function offsetAt(meta: PanelGridMeta, index: number): number {
  return meta.start_offset_hours + index * gridStepHours(meta)
}

/** Nearest lattice index for an offset hour (15-min snap). */
export function indexForOffset(offsetHours: number, meta: PanelGridMeta): number {
  return Math.round((offsetHours - meta.start_offset_hours) / gridStepHours(meta))
}

export type Series = (number | null)[]

/**
 * SVG path over inclusive lattice indices [from..to]. By default the Y value
 * at each index is read from `values` (nulls and non-finite values split the
 * path — a new M subpath starts after each gap, so honest nulls never
 * fabricate a line); pass a custom `yFor` to pre-scale values.
 */
export function pathForIndices(
  values: Series,
  from: number,
  to: number,
  xFor: (index: number) => number,
  yFor?: (index: number) => number | null,
): string {
  const resolveY = yFor ?? ((index: number): number | null => {
    const value = values[index]
    return value === null || value === undefined || !Number.isFinite(value)
      ? null
      : value
  })
  let path = ''
  let open = false
  for (let i = from; i <= to; i++) {
    const y = resolveY(i)
    if (y === null || !Number.isFinite(y)) {
      open = false
      continue
    }
    path += `${open ? 'L' : 'M'}${xFor(i).toFixed(2)} ${y.toFixed(2)}`
    open = true
  }
  return path
}

/** Contiguous inclusive index runs where predicate holds within [startIdx..endIdx]. */
export function runsWhere(
  predicate: (index: number) => boolean,
  startIdx: number,
  endIdx: number,
): Array<[number, number]> {
  const runs: Array<[number, number]> = []
  let runStart = -1
  for (let i = startIdx; i <= endIdx; i++) {
    if (predicate(i)) {
      if (runStart < 0) {
        runStart = i
      }
    } else if (runStart >= 0) {
      runs.push([runStart, i - 1])
      runStart = -1
    }
  }
  if (runStart >= 0) {
    runs.push([runStart, endIdx])
  }
  return runs
}

/**
 * Extend each run's END by one lattice step so adjacent styled segments
 * (e.g. solid off-duty P(t) vs dashed Duty P(t)) share their boundary edge
 * instead of leaving a one-step visual gap. Runs stay disjoint.
 */
export function padEndRuns(
  runs: Array<[number, number]>,
  startIdx: number,
  endIdx: number,
): Array<[number, number]> {
  return runs.map(([a, b]) => [Math.max(a, startIdx), Math.min(b + 1, endIdx)] as [number, number])
}

/** Shared vertical scale helper for one band. */
export interface YScale {
  top: number
  height: number
  vMin: number
  vMax: number
  y: (value: number) => number
}

export function makeYScale(top: number, height: number, vMin: number, vMax: number): YScale {
  const span = vMax - vMin
  return {
    top,
    height,
    vMin,
    vMax,
    y: (value) => top + height - ((value - vMin) / span) * height,
  }
}

/** Round `value` up to the next multiple of `step` (nice axis maxima). */
export function niceCeil(value: number, step: number): number {
  return Math.ceil(value / step) * step
}

/** Max of a series over [startIdx..endIdx], ignoring nulls; -Infinity if none. */
export function seriesMax(values: Series, startIdx: number, endIdx: number): number {
  let max = -Infinity
  for (let i = startIdx; i <= endIdx; i++) {
    const v = values[i]
    if (v !== null && Number.isFinite(v) && v > max) {
      max = v
    }
  }
  return max
}

/** State-class predicate factory shared by Track 2 (ADR-0001 muting). */
export function stateAt(grid: PanelGrid): (index: number) => PanelState {
  return (index) => grid.state[Math.min(Math.max(index, 0), grid.state.length - 1)]
}
