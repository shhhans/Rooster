/**
 * <PhysiologyPanelApp /> — root of the Rooster Physiology & Schedule Panel
 * (Slice 1, Issue #31; Slice 2, Issue #32).
 *
 * Pure static consumer of the rooster-panel-v1 snapshot (ADR-0004): pass the
 * parsed document via the `data` prop, or let the root fetch it from
 * `dataUrl` (default `/data/panel-data.json`). The panel computes no
 * physiology; it renders, slices and formats the exported contract.
 *
 * Slice 2 adds: five synchronized tracks (schedule swimlanes + four curve
 * tracks on the identical 15-min lattice), the cross-track crosshair with
 * the bottom monospace readout bar, per-track / per-curve visibility
 * switches, dual-arm overlay vs single-arm focus, the Realized Sensitivity
 * dashed overlay, the 2-column per-block diagnostic card grid and the
 * green-bordered scenario insight box.
 */
import { useEffect, useMemo, useState } from 'react'
import type { CurveKey, CurveVisibility, Lang, PanelData, PanelRun, PanelView,
  TimezoneFrame, TrackKey } from './types'
import { ALL_CURVES_ON } from './types'
import { makeT } from './i18n'
import { useCrosshair } from './CrosshairContext'
import { TopBar } from './components/TopBar'
import { ScenarioPills } from './components/ScenarioPills'
import { ControlBar } from './components/ControlBar'
import { SampleTabs } from './components/SampleTabs'
import { KpiCards } from './components/KpiCards'
import { Track1Swimlanes } from './components/Track1Swimlanes'
import { Track2Alertness } from './components/Track2Alertness'
import { Track3Feasibility } from './components/Track3Feasibility'
import { Track4Recovery } from './components/Track4Recovery'
import { Track5Circadian } from './components/Track5Circadian'
import { ReadoutBar } from './components/ReadoutBar'
import { DiagnosticCards } from './components/DiagnosticCards'
import { CrosshairProvider } from './CrosshairContext'
import './styles.css'

export interface PhysiologyPanelAppProps {
  /** Pre-parsed rooster-panel-v1 document (takes precedence over dataUrl). */
  data?: PanelData
  /** Static JSON URL fetched when no `data` prop is given. */
  dataUrl?: string
}

export type ViewMode = 'raw' | 'effective'

export function resolveView(run: PanelRun | undefined, mode: ViewMode): PanelView | null {
  if (!run) {
    return null
  }
  if (mode === 'raw') {
    return run.raw ?? run.effective
  }
  return run.effective ?? run.raw
}

/**
 * R1 Standards S1: clamp the shared crosshair index when the visible domain
 * shrinks (e.g. 144 h Tail turned off), so no stale pre-clamp index can leak
 * into any track, timestamp, state chip or readout cell.
 */
function CrosshairDomainClamp({ maxIndex }: { maxIndex: number | null }) {
  const crosshair = useCrosshair()
  useEffect(() => {
    if (maxIndex !== null && crosshair.index !== null && crosshair.index > maxIndex) {
      crosshair.commitIndex(maxIndex)
    }
  }, [maxIndex, crosshair])
  return null
}

export function PhysiologyPanelApp({ data, dataUrl }: PhysiologyPanelAppProps) {
  const [loaded, setLoaded] = useState<PanelData | null>(data ?? null)
  const [error, setError] = useState<string | null>(null)
  const [lang, setLang] = useState<Lang>('en')
  const [scenarioIndex, setScenarioIndex] = useState(0)
  const [arm, setArm] = useState<string>('')
  const [sampleIndex, setSampleIndex] = useState(0)
  const [mode, setMode] = useState<ViewMode>('effective')
  const [frame, setFrame] = useState<TimezoneFrame>('home')
  const [tailOn, setTailOn] = useState(false)
  const [trackVisible, setTrackVisible] = useState<Record<TrackKey, boolean>>({
    1: true, 2: true, 3: true, 4: true, 5: true,
  })
  const [curves, setCurves] = useState<CurveVisibility>(ALL_CURVES_ON)
  const [armFocus, setArmFocus] = useState<'both' | 'focus'>('both')
  const [realizedOn, setRealizedOn] = useState(false)

  useEffect(() => {
    if (data) {
      setLoaded(data)
      return
    }
    let cancelled = false
    fetch(dataUrl ?? '/data/panel-data.json')
      .then((response) => {
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`)
        }
        return response.json() as Promise<PanelData>
      })
      .then((document_) => {
        if (!cancelled) {
          setLoaded(document_)
        }
      })
      .catch(() => {
        if (!cancelled) {
          setError('load-error')
        }
      })
    return () => {
      cancelled = true
    }
  }, [data, dataUrl])

  const t = makeT(lang)
  const panel = loaded

  // Default arm: the first non-baseline comparison arm (baseline stays as the
  // fixed left KPI card).
  const scenario = panel?.scenarios[Math.min(scenarioIndex, (panel?.scenarios.length ?? 1) - 1)]
  const comparisonArms = useMemo(() => {
    if (!panel) {
      return [] as string[]
    }
    return Object.keys(panel.arms).filter((name) => panel.arms[name].role !== 'baseline' && scenario?.runs[name]?.length)
  }, [panel, scenario])

  // Baseline arm is identified by its declared role (ADR-0004 §1), never by
  // a hardcoded arm-name string.
  const baselineArm = useMemo(() => {
    if (!panel) {
      return ''
    }
    return Object.entries(panel.arms).find(([, meta]) => meta.role === 'baseline')?.[0]
      ?? Object.keys(panel.arms)[0] ?? ''
  }, [panel])
  const baselineArmLabel = panel?.arms[baselineArm]?.label ?? 'Baseline'

  const hasComparisonArm = comparisonArms.length > 0
  const activeArm = hasComparisonArm ? (comparisonArms.includes(arm) ? arm : comparisonArms[0]) : baselineArm
  const run = scenario?.runs[activeArm]?.[Math.min(sampleIndex, (scenario?.runs[activeArm]?.length ?? 1) - 1)]
  const view = hasComparisonArm ? resolveView(run, mode) : null
  const baselineRun = scenario?.runs[baselineArm]?.[Math.min(sampleIndex, (scenario?.runs[baselineArm]?.length ?? 1) - 1)]
  const baselineView = resolveView(baselineRun, 'effective')

  const onCurve = (key: CurveKey) => {
    setCurves((prev) => ({ ...prev, [key]: !prev[key] }))
  }
  const onTrack = (key: TrackKey) => {
    setTrackVisible((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  // Realized Sensitivity overlay rides on the current view's realized grid
  // (present for effective passing plans only — honest availability).
  const selectedView = view ?? baselineView
  const effectiveFocus = hasComparisonArm ? armFocus : 'both'
  const realizedAvailable = Boolean(selectedView?.realized)
  const realizedGrid = realizedOn && selectedView?.realized
    ? panel?.grids[selectedView.realized.grid_id] ?? null
    : null

  if (error) {
    return (
      <div className="panel-root" data-testid="panel-root">
        <div className="panel-error" role="alert">{t('loadError')}</div>
      </div>
    )
  }
  if (!panel || !scenario) {
    return (
      <div className="panel-root" data-testid="panel-root">
        <div className="panel-loading">{t('loading')}</div>
      </div>
    )
  }

  return (
    <div className="panel-root" data-testid="panel-root" data-lang={lang}>
      <TopBar
        panel={panel}
        lang={lang}
        onToggleLang={() => setLang(lang === 'en' ? 'zh' : 'en')}
        t={t}
      />
      <ScenarioPills
        scenarios={panel.scenarios}
        activeIndex={Math.min(scenarioIndex, panel.scenarios.length - 1)}
        onSelect={setScenarioIndex}
        t={t}
      />
      <ControlBar
        arms={panel.arms}
        comparisonArms={comparisonArms}
        arm={hasComparisonArm ? activeArm : ''}
        onArm={setArm}
        mode={hasComparisonArm ? mode : 'effective'}
        onMode={setMode}
        frame={frame}
        onFrame={setFrame}
        tailOn={tailOn}
        onTail={setTailOn}
        rawAvailable={hasComparisonArm && Boolean(run?.raw) && run?.raw !== run?.effective}
        scenario={scenario}
        trackVisible={trackVisible}
        onTrack={onTrack}
        armFocus={armFocus}
        onArmFocus={setArmFocus}
        realizedOn={realizedOn}
        onRealized={setRealizedOn}
        realizedAvailable={realizedAvailable}
        t={t}
      />
      <CrosshairProvider>
        <CrosshairDomainClamp maxIndex={tailOn ? null : panel.grid.horizon_end_index} />
        <div className="panel-body">
          <main className="panel-main">
            {hasComparisonArm && mode === 'raw' && run && !run.raw && (
              <div className="panel-note" role="status">{t('noRawPlan')}</div>
            )}
            <KpiCards
              baselineView={baselineView}
              view={view}
              comparison={view?.comparison ?? null}
              baselineArmLabel={baselineArmLabel}
              comparisonArmLabel={panel.arms[activeArm]?.label ?? activeArm}
              run={run}
              realizedKpis={realizedOn ? view?.realized?.kpis ?? null : null}
              hasComparisonArm={hasComparisonArm}
              t={t}
            />
            {trackVisible[1] && (
              <Track1Swimlanes
                panel={panel}
                scenario={scenario}
                baselineView={baselineView}
                view={view}
                mode={mode}
                frame={frame}
                tailOn={tailOn}
                armFocus={effectiveFocus}
                t={t}
              />
            )}
            {trackVisible[2] && (
              <Track2Alertness
                panel={panel}
                scenario={scenario}
                frame={frame}
                tailOn={tailOn}
                view={view}
                baselineView={baselineView}
                realizedGrid={realizedGrid}
                curves={curves}
                onCurve={onCurve}
                armFocus={effectiveFocus}
                t={t}
              />
            )}
            {trackVisible[3] && (
              <Track3Feasibility
                panel={panel}
                scenario={scenario}
                frame={frame}
                tailOn={tailOn}
                view={view}
                baselineView={baselineView}
                realizedGrid={realizedGrid}
                curves={curves}
                onCurve={onCurve}
                armFocus={effectiveFocus}
                t={t}
              />
            )}
            {trackVisible[4] && (
              <Track4Recovery
                panel={panel}
                scenario={scenario}
                frame={frame}
                tailOn={tailOn}
                view={view}
                baselineView={baselineView}
                realizedGrid={realizedGrid}
                curves={curves}
                onCurve={onCurve}
                armFocus={effectiveFocus}
                t={t}
              />
            )}
            {trackVisible[5] && (
              <Track5Circadian
                panel={panel}
                scenario={scenario}
                frame={frame}
                tailOn={tailOn}
                view={view}
                baselineView={baselineView}
                realizedGrid={realizedGrid}
                curves={curves}
                onCurve={onCurve}
                armFocus={effectiveFocus}
                t={t}
              />
            )}
            <ReadoutBar
              panel={panel}
              scenario={scenario}
              baselineView={baselineView}
              view={view}
              frame={frame}
              tailOn={tailOn}
              baselineArmLabel={baselineArmLabel}
              comparisonArmLabel={panel.arms[activeArm]?.label ?? activeArm}
              hasComparisonArm={hasComparisonArm}
              t={t}
            />
            <DiagnosticCards
              scenario={scenario}
              view={selectedView}
              mode={hasComparisonArm ? mode : 'effective'}
              comparison={view?.comparison ?? null}
              lang={lang}
              t={t}
            />
          </main>
          <SampleTabs
            runs={scenario.runs[activeArm] ?? []}
            activeIndex={Math.min(sampleIndex, (scenario.runs[activeArm]?.length ?? 1) - 1)}
            onSelect={setSampleIndex}
            t={t}
          />
        </div>
      </CrosshairProvider>
    </div>
  )
}

export default PhysiologyPanelApp
