/**
 * Cross-track synchronized crosshair state (Issue #32).
 *
 * One shared lattice index drives the vertical crosshair of every visible
 * track and the bottom readout bar. Hover moves it (when unlocked), a click
 * or Enter locks it, Escape unlocks, and keyboard arrows move it in exact
 * 15-min steps (Shift = 1 h, PageUp/PageDown = 6 h) for keyboard access.
 */
import { createContext, useCallback, useContext, useMemo, useState } from 'react'
import type { ReactNode } from 'react'

export interface CrosshairApi {
  /** Current shared lattice index, or null before any hover/keystroke. */
  index: number | null
  /** True when pinned by click / Enter (hover no longer moves it). */
  locked: boolean
  /** Pointer hover: ignored while locked. */
  hoverIndex: (index: number | null) => void
  /** Forced set (keyboard navigation) that also works while locked. */
  commitIndex: (index: number) => void
  /** Click / Enter: lock at index, or unlock when already locked there. */
  toggleLock: (index: number) => void
  /** Escape: release the lock, keep the position. */
  unlock: () => void
}

const CrosshairContext = createContext<CrosshairApi | null>(null)

export function CrosshairProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<{ index: number | null; locked: boolean }>({
    index: null,
    locked: false,
  })

  const hoverIndex = useCallback((index: number | null) => {
    setState((prev) => (prev.locked ? prev : { index, locked: false }))
  }, [])
  const commitIndex = useCallback((index: number) => {
    setState((prev) => ({ index, locked: prev.locked }))
  }, [])
  const toggleLock = useCallback((index: number) => {
    setState((prev) =>
      prev.locked && prev.index === index ? { index, locked: false } : { index, locked: true },
    )
  }, [])
  const unlock = useCallback(() => {
    setState((prev) => ({ ...prev, locked: false }))
  }, [])

  const api = useMemo<CrosshairApi>(
    () => ({ ...state, hoverIndex, commitIndex, toggleLock, unlock }),
    [state, hoverIndex, commitIndex, toggleLock, unlock],
  )
  return <CrosshairContext.Provider value={api}>{children}</CrosshairContext.Provider>
}

export function useCrosshair(): CrosshairApi {
  const api = useContext(CrosshairContext)
  if (!api) {
    throw new Error('useCrosshair must be used inside <CrosshairProvider>')
  }
  return api
}
