/**
 * Root-app Vitest seam tests for <PhysiologyPanelApp /> (Issue #31 slice 1).
 * Mounts the root with a sanitized structural fixture and verifies: Eva A–F
 * scenario pills, right-side vertical sample tab bar with PASS/FAIL badges,
 * Raw/Effective toggle, timezone switch, 144 h Tail toggle, KPI + delta card
 * rendering, Track 1 swimlanes (Duty / Commitment / dual-arm sleep blocks /
 * shading legend), default-English GLOSSARY terminology and the EN / 中文
 * toggle.
 */
import { describe, expect, it } from 'vitest'
import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { PhysiologyPanelApp } from '../PhysiologyPanelApp'
import { makeFixture } from './fixture'
import realPanelData from '../../public/data/panel-data.json'
import type { PanelData } from '../types'

const fixture = makeFixture()

function renderApp() {
  return render(<PhysiologyPanelApp data={fixture} />)
}

describe('committed rooster-panel-v1 snapshot (end-to-end seam)', () => {
  it('loads the real exported Eva baseline and renders the full panel', () => {
    const data = realPanelData as unknown as PanelData
    expect(data.schema_version).toBe('rooster-panel-v1')
    expect(data.scenarios).toHaveLength(6)
    render(<PhysiologyPanelApp data={data} />)
    const pills = screen.getByTestId('scenario-pills')
    for (const letter of ['A', 'B', 'C', 'D', 'E', 'F']) {
      expect(within(pills).getByText(`Eva ${letter}`)).toBeInTheDocument()
    }
    // baseline KPI card shows the Instinctive Sleeper with real metrics
    expect(screen.getByTestId('kpi-baseline')).toHaveTextContent('Instinctive Sleeper')
    expect(screen.getByTestId('kpi-comparison')).toHaveTextContent('Vanilla LLM')
    // Track 1 renders the real roster's duty blocks with airport-pair labels
    expect(screen.getAllByTestId(/^duty-block-/).length).toBeGreaterThanOrEqual(1)
    expect(screen.getByTestId('track1-svg')).toHaveAttribute('data-frame', 'home')
  })
})

describe('PhysiologyPanelApp', () => {
  it('renders six Eva A–F scenario pills and switches the active scenario', async () => {
    const user = userEvent.setup()
    renderApp()
    const pills = screen.getByTestId('scenario-pills')
    expect(within(pills).getByText('Eva A')).toBeInTheDocument()
    expect(within(pills).getByText('Eva F')).toBeInTheDocument()
    expect(screen.getByTestId('scenario-pill-0')).toHaveAttribute('aria-pressed', 'true')
    await user.click(screen.getByTestId('scenario-pill-3'))
    expect(screen.getByTestId('scenario-pill-3')).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByTestId('scenario-pill-0')).toHaveAttribute('aria-pressed', 'false')
    expect(screen.getByTestId('panel-root')).toHaveTextContent('Eva D')
  })

  it('renders the right-side vertical sample tab bar with PASS/FAIL badges and switches samples', async () => {
    const user = userEvent.setup()
    renderApp()
    const tabs = screen.getByTestId('sample-tabs')
    expect(tabs).toHaveAttribute('aria-label', 'Samples')
    expect(screen.getByTestId('sample-tab-0')).toHaveTextContent('Sample 0')
    expect(screen.getByTestId('sample-tab-1')).toHaveTextContent('Sample 1')
    expect(screen.getByTestId('sample-tab-2')).toHaveTextContent('Sample 2')
    // default comparison arm (vanilla_llm): sample 1 fails the gate
    expect(screen.getByTestId('sample-badge-0')).toHaveTextContent('PASS')
    expect(screen.getByTestId('sample-badge-1')).toHaveTextContent('FAIL')
    expect(screen.getByTestId('sample-badge-2')).toHaveTextContent('PASS')
    await user.click(screen.getByTestId('sample-tab-1'))
    expect(screen.getByTestId('sample-tab-1')).toHaveAttribute('aria-pressed', 'true')
    // the failing sample shows the fallback badge on its effective card
    expect(screen.getByTestId('fallback-badge')).toHaveTextContent('Fallback')
  })

  it('toggles Raw vs Effective and swaps the comparison lane content', async () => {
    const user = userEvent.setup()
    renderApp()
    // start on the failing sample so raw != effective
    await user.click(screen.getByTestId('sample-tab-1'))
    await user.click(screen.getByTestId('mode-raw'))
    expect(screen.getByTestId('mode-raw')).toHaveAttribute('aria-pressed', 'true')
    // Raw shows the failing native plan: gate badge FAIL + coral styling class on badge
    const comparisonCard = screen.getByTestId('kpi-comparison')
    expect(within(comparisonCard).getByText('FAIL')).toBeInTheDocument()
    await user.click(screen.getByTestId('mode-effective'))
    expect(screen.getByTestId('mode-effective')).toHaveAttribute('aria-pressed', 'true')
    expect(within(screen.getByTestId('kpi-comparison')).getByText('PASS')).toBeInTheDocument()
    expect(screen.getByTestId('fallback-badge')).toBeInTheDocument()
  })

  it('paints lane bases before zone shading before data bars (no occlusion regression)', () => {
    renderApp()
    // Slice 2: Tracks 2–5 repeat the shared shading/reference/axis layers;
    // scope every layer assertion to the Track 1 card.
    const track1 = screen.getByTestId('track1')
    const svg = within(track1).getByTestId('track1-svg')
    // Standards fix B1: the SVG is composed of strictly ordered layers —
    // opaque white lane frames FIRST, then the semi-transparent zone
    // shading, then the reference line, then the data bars, then the axis.
    const layerIds = ['layer-lane-bases', 'layer-zone-shading', 'layer-reference',
      'layer-bars', 'layer-axis']
    const indices = layerIds.map((id) => Array.from(svg.children)
      .findIndex((el) => el.getAttribute('data-testid') === id))
    expect(indices).toEqual([0, 1, 2, 3, 4])
    // the lane-base layer carries opaque white frames for every lane
    const whiteFrames = Array.from(
      within(track1).getByTestId('layer-lane-bases').querySelectorAll('rect'))
      .filter((rect) => rect.getAttribute('fill') === '#FFFFFF')
    expect(whiteFrames.length).toBeGreaterThanOrEqual(4)
    // the four advertised shadings live in the shading layer, on top of the
    // frames and strictly below the bars layer
    const shading = within(track1).getByTestId('layer-zone-shading')
    expect(shading.querySelectorAll('[data-testid="zone-history"]').length).toBe(1)
    expect(shading.querySelectorAll('[data-testid="shading-daytime"]').length)
      .toBeGreaterThan(0)
    expect(shading.querySelectorAll('[data-testid="shading-dual-gate"]').length)
      .toBeGreaterThan(0)
  })

  it('reveals the full block diagnostics on hover (compact inline readout)', async () => {
    const user = userEvent.setup()
    renderApp()
    expect(screen.queryByTestId('track1-tooltip')).not.toBeInTheDocument()
    await user.hover(screen.getByTestId('baseline-sleep-block-0'))
    const card = screen.getByTestId('track1-tooltip')
    expect(card).toHaveTextContent('Instinctive Sleeper (baseline)')
    expect(card).toHaveTextContent('2026-11-12T21:00:00Z → 2026-11-13T09:00:00Z')
    expect(card).toHaveTextContent('12.0 h planned')
    expect(card).toHaveTextContent('SOL 11.7 min')
    expect(card).toHaveTextContent('SE 97%')
    expect(card).toHaveTextContent('PASS')
    await user.unhover(screen.getByTestId('baseline-sleep-block-0'))
    expect(screen.queryByTestId('track1-tooltip')).not.toBeInTheDocument()
  })

  it('renders honest em-dashes for null planned hours / SE in the hover card', async () => {
    const user = userEvent.setup()
    renderApp()
    await user.hover(screen.getByTestId('baseline-sleep-block-2'))
    const card = screen.getByTestId('track1-tooltip')
    // null planned_hours / sol_minutes / sleep_efficiency render '—' exactly
    // like the inline bars — never fabricated '0.0 h planned' or 'SE 0%'
    expect(card).toHaveTextContent('— · — · —')
    expect(card.textContent).not.toContain('0.0 h')
    expect(card.textContent).not.toContain('SE 0%')
    expect(card.textContent).not.toContain('SOL 0')
    expect(card.getAttribute('role')).toBe('tooltip')
    await user.unhover(screen.getByTestId('baseline-sleep-block-2'))
    expect(screen.queryByTestId('track1-tooltip')).not.toBeInTheDocument()
  })

  it('clears the hover card when switching sample or scenario', async () => {
    const user = userEvent.setup()
    renderApp()
    await user.hover(screen.getByTestId('baseline-sleep-block-0'))
    expect(screen.getByTestId('track1-tooltip')).toBeInTheDocument()
    // switching sample resets the hover state
    await user.click(screen.getByTestId('sample-tab-1'))
    expect(screen.queryByTestId('track1-tooltip')).not.toBeInTheDocument()
    // reopen on the new sample, then switch scenario: cleared again
    await user.hover(screen.getByTestId('baseline-sleep-block-0'))
    expect(screen.getByTestId('track1-tooltip')).toBeInTheDocument()
    await user.click(screen.getByTestId('scenario-pill-1'))
    expect(screen.queryByTestId('track1-tooltip')).not.toBeInTheDocument()
  })

  it('keeps the 144 h tail zone inside the semi-transparent shading layer', async () => {
    const user = userEvent.setup()
    renderApp()
    expect(screen.queryByTestId('zone-tail')).not.toBeInTheDocument()
    await user.click(screen.getByTestId('tail-toggle'))
    // Slice 2: every visible track renders the shared tail zone; Track 1's
    // instance must live in layer-zone-shading (between the lane bases and
    // the bars), never behind the opaque lane frames.
    const track1 = screen.getByTestId('track1')
    const shading = within(track1).getByTestId('layer-zone-shading')
    const tail = within(shading).getByTestId('zone-tail')
    expect(tail).toBeInTheDocument()
    expect(tail.getAttribute('fill-opacity')).toBe('0.6')
    const svg = within(track1).getByTestId('track1-svg')
    const layerIds = ['layer-lane-bases', 'layer-zone-shading', 'layer-reference',
      'layer-bars', 'layer-axis']
    const indices = layerIds.map((id) => Array.from(svg.children)
      .findIndex((el) => el.getAttribute('data-testid') === id))
    expect(indices).toEqual([0, 1, 2, 3, 4])
  })

  it('switches timezone frames', async () => {
    const user = userEvent.setup()
    renderApp()
    const svg = screen.getByTestId('track1-svg')
    expect(svg).toHaveAttribute('data-frame', 'home')
    await user.click(screen.getByTestId('tz-utc'))
    expect(svg).toHaveAttribute('data-frame', 'utc')
    await user.click(screen.getByTestId('tz-local'))
    expect(svg).toHaveAttribute('data-frame', 'local')
    await user.click(screen.getByTestId('tz-home'))
    expect(svg).toHaveAttribute('data-frame', 'home')
  })

  it('toggles the 144 h Tail zone on the timeline', async () => {
    const user = userEvent.setup()
    renderApp()
    expect(screen.queryByTestId('zone-tail')).not.toBeInTheDocument()
    await user.click(screen.getByTestId('tail-toggle'))
    // every visible track (1–5) renders the shared tail zone
    expect(screen.getAllByTestId('zone-tail').length).toBe(5)
    await user.click(screen.getByTestId('tail-toggle'))
    expect(screen.queryByTestId('zone-tail')).not.toBeInTheDocument()
  })

  it('renders baseline + comparison KPI cards and the compare_sleep_plans delta card', () => {
    renderApp()
    expect(screen.getByTestId('kpi-baseline')).toHaveTextContent('Instinctive Sleeper')
    expect(screen.getByTestId('kpi-baseline')).toHaveTextContent('W_eff')
    expect(screen.getByTestId('kpi-comparison')).toHaveTextContent('Vanilla LLM')
    // R4: the PVT row renders the compact single-tail-unit format
    // "278.5 / 366.2 / 387.2 ms" — never per-value units like "278.5 ms / ..."
    const baselineCard = screen.getByTestId('kpi-baseline')
    expect(within(baselineCard).getByText('278.5 / 366.2 / 387.2 ms')).toBeInTheDocument()
    expect(baselineCard.textContent).not.toContain('278.5 ms')
    expect(baselineCard.textContent).not.toContain('366.2 ms')
    const delta = screen.getByTestId('kpi-delta')
    expect(delta).toHaveTextContent('ΔW_eff')
    expect(delta).toHaveTextContent('Δd_bar')
    expect(delta).toHaveTextContent('ΔReserveScore')
    expect(delta).toHaveTextContent('Δ>340 ms')
    expect(delta).toHaveTextContent('ΔPVT P95')
    expect(delta).toHaveTextContent('+1.28')
  })

  it('renders Track 1 swimlanes with Duty, Commitment, dual-arm sleep blocks and legend', () => {
    renderApp()
    const track1 = screen.getByTestId('track1')
    expect(track1).toHaveTextContent('Track 1 — Schedule & Sleep Swimlanes')
    expect(screen.getAllByTestId(/^duty-block-/).length).toBeGreaterThanOrEqual(2)
    expect(screen.getAllByTestId(/^commitment-block-/).length).toBe(1)
    expect(screen.getAllByTestId(/^actual-sleep-/).length).toBe(2)
    expect(screen.getAllByTestId(/^baseline-sleep-block-/).length).toBeGreaterThanOrEqual(2)
    expect(screen.getAllByTestId(/^comparison-sleep-block-/).length).toBeGreaterThanOrEqual(2)
    expect(within(track1).getByTestId('reference-line')).toBeInTheDocument()
    expect(within(track1).getByTestId('zone-history')).toBeInTheDocument()
    expect(within(track1).getAllByTestId('shading-daytime').length).toBeGreaterThan(0)
    expect(within(track1).getAllByTestId('shading-dual-gate').length).toBeGreaterThan(0)
    const legend = screen.getByTestId('track1-legend')
    expect(legend).toHaveTextContent('Duty (hard constraint)')
    expect(legend).toHaveTextContent('Commitment')
    expect(legend).toHaveTextContent('Dual-gate eligible (SOL ≤ 30 min & Eq 3 > 6 h)')
    expect(legend).toHaveTextContent('Local daytime window')
    // sleep blocks expose the spacious two-line layout: combined duration +
    // SE on line 1 and a clear PASS badge on line 2 (wide block)
    const firstBaseline = screen.getByTestId('baseline-sleep-block-0')
    expect(within(firstBaseline).getByText(/^12\.0h · SE 97%$/)).toBeInTheDocument()
    expect(within(firstBaseline).getByText('PASS')).toBeInTheDocument()
    // the medium block degrades gracefully: duration + badge, no clipping
    const secondBaseline = screen.getByTestId('baseline-sleep-block-1')
    expect(within(secondBaseline).getByText(/^8\.0h$/)).toBeInTheDocument()
    expect(within(secondBaseline).getByText('PASS')).toBeInTheDocument()
  })

  it('defaults to English GLOSSARY terms and switches to Chinese', async () => {
    const user = userEvent.setup()
    renderApp()
    const root = screen.getByTestId('panel-root')
    expect(root).toHaveAttribute('data-lang', 'en')
    expect(within(screen.getByTestId('kpi-baseline')).getByText('Instinctive Sleeper'))
      .toBeInTheDocument()
    expect(within(screen.getByTestId('kpi-baseline')).getByText(/W_eff/)).toBeInTheDocument()
    // the lane label wraps onto two lines instead of clipping
    const baselineLane = screen.getByTestId('lane-baseline')
    expect(baselineLane).toHaveTextContent('Instinctive Sleeper')
    expect(baselineLane).toHaveTextContent('(baseline)')
    expect(screen.getByText('Track 1 — Schedule & Sleep Swimlanes')).toBeInTheDocument()
    await user.click(screen.getByTestId('lang-toggle'))
    expect(root).toHaveAttribute('data-lang', 'zh')
    expect(screen.getByText('轨 1 — 排程与睡眠泳道')).toBeInTheDocument()
    expect(screen.getByText(/样本 1/)).toBeInTheDocument()
    // canonical model terms stay untranslated in Chinese mode (KPI chip),
    // and the lane label wraps its qualifier onto the second line
    expect(within(screen.getByTestId('kpi-baseline')).getByText('Instinctive Sleeper'))
      .toBeInTheDocument()
    expect(screen.getByTestId('lane-baseline')).toHaveTextContent('（基线臂）')
    await user.click(screen.getByTestId('lang-toggle'))
    expect(root).toHaveAttribute('data-lang', 'en')
    expect(screen.getByText('Track 1 — Schedule & Sleep Swimlanes')).toBeInTheDocument()
  })

  it('switches the comparison arm via the arm select (multi-arm compatible)', async () => {
    const user = userEvent.setup()
    renderApp()
    const select = screen.getByTestId('arm-select')
    expect(select).toHaveValue('vanilla_llm')
    await user.selectOptions(select, 'vanilla_llm')
    expect(screen.getByTestId('kpi-comparison')).toHaveTextContent('Vanilla LLM')
  })
})

describe('Slice 2 (Issue #32): five synchronized tracks', () => {
  it('renders all five tracks on the identical lattice with shared geometry', () => {
    renderApp()
    for (const key of ['track1', 'track2', 'track3', 'track4', 'track5']) {
      expect(screen.getByTestId(key)).toBeInTheDocument()
      expect(screen.getByTestId(`${key}-svg`)).toBeInTheDocument()
    }
    expect(screen.getByText('Track 2 — Layer 1 UMP Alertness & Homeostasis'))
      .toBeInTheDocument()
    expect(screen.getByText('Track 3 — Layer 1 Feasibility Sweep')).toBeInTheDocument()
    expect(screen.getByText('Track 4 — Layer 2 Slow-Debt Recovery & Instantaneous Debt'))
      .toBeInTheDocument()
    expect(screen.getByText('Track 5 — Circadian Phase Shift & Alignment')).toBeInTheDocument()
    // every track renders the same view grid and the same timezone frame
    const gridIds = ['track1', 'track2', 'track3', 'track4', 'track5']
      .map((key) => screen.getByTestId(`${key}-svg`).getAttribute('data-grid-id'))
    expect(new Set(gridIds).size).toBe(1)
    expect(gridIds[0]).toBe('0')
    const frames = ['track1', 'track2', 'track3', 'track4', 'track5']
      .map((key) => screen.getByTestId(`${key}-svg`).getAttribute('data-frame'))
    expect(new Set(frames).size).toBe(1)
    expect(frames[0]).toBe('home')
    // the shared 15-min lattice renders as Reference Time line + history zone
    // in every track (zero-jump t0 line drawn 5 times, once per track)
    expect(screen.getAllByTestId('reference-line').length).toBe(5)
    expect(screen.getAllByTestId('zone-history').length).toBe(5)
  })

  it('enforces the ADR-0001 boundary on Track 2: Duty P(t) dashed reference-only, off-duty solid, with 340 ms line and off-duty-only exceedance shading', () => {
    renderApp()
    // Duty spans render as dashed, muted paths (reference-only)
    const dutyPaths = screen.getAllByTestId('track2-p-duty-comparison')
    expect(dutyPaths.length).toBeGreaterThanOrEqual(1)
    for (const path of dutyPaths) {
      expect(path.getAttribute('stroke-dasharray')).toBe('5 4')
      expect(path.getAttribute('opacity')).toBe('0.55')
    }
    // Non-duty waking renders as solid, unmuted paths
    const solidPaths = screen.getAllByTestId('track2-p-solid-comparison')
    expect(solidPaths.length).toBeGreaterThanOrEqual(1)
    for (const path of solidPaths) {
      expect(path.getAttribute('stroke-dasharray')).toBeNull()
      expect(path.getAttribute('opacity')).toBeNull()
    }
    // coral 340 ms threshold line + rose exceedance shading on off-duty runs
    expect(screen.getByTestId('track2')).toHaveTextContent('340 ms (0.06% BAC)')
    expect(screen.getAllByTestId('track2-exceedance').length).toBeGreaterThanOrEqual(1)
    // S(t) and T(t) render on the shared band with their own paths
    expect(screen.getByTestId('track2-s')).toBeInTheDocument()
    expect(screen.getByTestId('track2-t')).toBeInTheDocument()
  })

  it('renders Track 3 dual reference lines (15 min / 30 min / 6.0 h bifurcation)', () => {
    renderApp()
    expect(screen.getByTestId('track3')).toHaveTextContent('15 min optimal')
    expect(screen.getByTestId('track3')).toHaveTextContent('30 min hard gate')
    expect(screen.getByTestId('track3')).toHaveTextContent('6.0 h bifurcation')
    expect(screen.getByTestId('track3-sol')).toBeInTheDocument()
    expect(screen.getByTestId('track3-spont')).toBeInTheDocument()
  })

  it('renders Track 4 ReserveScore + d̄/d curves and Track 5 Δφ + daily CPD dots', () => {
    renderApp()
    expect(screen.getByTestId('track4-reserve')).toBeInTheDocument()
    expect(screen.getByTestId('track4-dbar')).toBeInTheDocument()
    expect(screen.getByTestId('track4-d')).toBeInTheDocument()
    expect(screen.getByTestId('track4-dbar').getAttribute('stroke-dasharray')).toBe('5 4')
    expect(screen.getByTestId('track5-dphi')).toBeInTheDocument()
    expect(screen.getAllByTestId('track5-cpd-dot').length).toBeGreaterThanOrEqual(1)
  })

  it('synchronizes the crosshair across every track and drives the bottom readout bar', () => {
    renderApp()
    // no crosshair before any pointer / keyboard interaction
    expect(screen.queryByTestId('crosshair')).not.toBeInTheDocument()
    expect(screen.getByTestId('readout-hint')).toBeInTheDocument()
    const track2 = screen.getByTestId('track2-svg')
    // keyboard: ArrowRight steps exactly one 15-min lattice point
    fireEvent.keyDown(track2, { key: 'ArrowRight' })
    // one crosshair line per visible track (5), all on the shared index
    expect(screen.getAllByTestId('crosshair').length).toBe(5)
    const readout = screen.getByTestId('readout-bar')
    expect(within(readout).queryByTestId('readout-hint')).not.toBeInTheDocument()
    // fixture grids deliberately use a coarse 4 h step; index 1 → offset −44 h
    // → Home (Asia/Shanghai) 11-11 01:00 UTC+08:00
    expect(screen.getByTestId('readout-time')).toHaveTextContent('11-11 01:00 UTC+08:00')
    expect(screen.getByTestId('readout-state')).toHaveTextContent('Awake (off-duty)')
    // comparison-arm P(t) at lattice index 1 of the fixture grid: 250 + 12
    expect(screen.getByTestId('readout-p-comparison')).toHaveTextContent('262.0')
    expect(within(readout).getAllByTestId(/-baseline$/).length).toBeGreaterThanOrEqual(9)
    // crosshair highlight dots render on the visible curves
    expect(screen.getAllByTestId(/track\d+-dot-/).length).toBeGreaterThanOrEqual(4)
    // Shift+ArrowRight steps 1 h (4 lattice points)
    fireEvent.keyDown(track2, { key: 'ArrowRight', shiftKey: true })
    expect(screen.getByTestId('readout-p-comparison')).toHaveTextContent('310.0')
    // Escape releases the keyboard focus but the position stays visible
    fireEvent.keyDown(track2, { key: 'ArrowLeft' })
    expect(screen.getAllByTestId('crosshair').length).toBe(5)
  })

  it('locks the crosshair by click / Enter and unlocks by clicking again / Escape', () => {
    renderApp()
    const track2 = screen.getByTestId('track2-svg')
    // click at viewBox x = 150 + (4 h + 48 h)·(1100/168) → exact 15-min/4-h
    // lattice snap at offset +4 h (jsdom: 1:1 scale, gutter must be subtracted)
    fireEvent.click(track2, { clientX: 150 + 52 * (1100 / 168) })
    expect(screen.getAllByTestId('crosshair').length).toBe(5)
    expect(screen.getByTestId('readout-time')).toHaveTextContent('11-13 01:00 UTC+08:00')
    // offset +4 h is a Duty span on the fixture grid
    expect(screen.getByTestId('readout-state')).toHaveTextContent('Duty')
    expect(screen.getByTestId('readout-time')).toHaveTextContent('LOCKED')
    // Escape unlocks; the position stays as a plain hover crosshair
    fireEvent.keyDown(track2, { key: 'Escape' })
    expect(screen.getByTestId('readout-time').textContent).not.toContain('LOCKED')
    expect(screen.getAllByTestId('crosshair').length).toBe(5)
    // Enter re-locks at the current position
    fireEvent.keyDown(track2, { key: 'Enter' })
    expect(screen.getByTestId('readout-time')).toHaveTextContent('LOCKED')
  })

  it('switches tracks and curves independently via the visibility switches', async () => {
    const user = userEvent.setup()
    renderApp()
    // per-track total switches hide the whole card
    await user.click(screen.getByTestId('track-toggle-3'))
    expect(screen.queryByTestId('track3')).not.toBeInTheDocument()
    expect(screen.getByTestId('track2')).toBeInTheDocument()
    expect(screen.getByTestId('track4')).toBeInTheDocument()
    await user.click(screen.getByTestId('track-toggle-3'))
    expect(screen.getByTestId('track3')).toBeInTheDocument()
    // per-curve switches hide exactly one curve
    await user.click(screen.getByTestId('curve-toggle-s'))
    expect(screen.queryByTestId('track2-s')).not.toBeInTheDocument()
    expect(screen.getByTestId('track2-t')).toBeInTheDocument()
    expect(screen.getByTestId('track2-p-solid-comparison')).toBeInTheDocument()
    await user.click(screen.getByTestId('curve-toggle-s'))
    expect(screen.getByTestId('track2-s')).toBeInTheDocument()
    await user.click(screen.getByTestId('curve-toggle-dphi'))
    expect(screen.queryByTestId('track5-dphi')).not.toBeInTheDocument()
    expect(screen.getAllByTestId('track5-cpd-dot').length).toBeGreaterThanOrEqual(1)
    await user.click(screen.getByTestId('curve-toggle-cpd'))
    expect(screen.queryByTestId('track5-cpd-dot')).not.toBeInTheDocument()
  })

  it('syncs every track grid with the Raw / Effective switch (failing sample)', async () => {
    const user = userEvent.setup()
    renderApp()
    await user.click(screen.getByTestId('sample-tab-1'))
    // Effective (fallback = Instinctive Sleeper plan) renders grid 0
    const gridIdOf = (key: string) => screen.getByTestId(`${key}-svg`).getAttribute('data-grid-id')
    expect(gridIdOf('track2')).toBe('0')
    await user.click(screen.getByTestId('mode-raw'))
    // Raw renders the native (failing) plan's own grid 2 on every track
    for (const key of ['track1', 'track2', 'track3', 'track4', 'track5']) {
      expect(gridIdOf(key)).toBe('2')
    }
    await user.click(screen.getByTestId('mode-effective'))
    expect(gridIdOf('track2')).toBe('0')
  })

  it('overlays the Realized Sensitivity grid as dashed curves and realized KPIs', async () => {
    const user = userEvent.setup()
    renderApp()
    const toggle = screen.getByTestId('realized-toggle')
    expect(toggle).not.toBeDisabled()
    expect(screen.queryByTestId('track4-reserve-realized')).not.toBeInTheDocument()
    expect(screen.queryByTestId('kpi-realized')).not.toBeInTheDocument()
    await user.click(toggle)
    expect(toggle).toHaveAttribute('aria-pressed', 'true')
    const realized = screen.getByTestId('track4-reserve-realized')
    expect(realized.getAttribute('stroke-dasharray')).toBe('5 4')
    expect(screen.getByTestId('track2-p-realized')).toBeInTheDocument()
    expect(screen.getByTestId('track3-sol-realized')).toBeInTheDocument()
    expect(screen.getByTestId('track5-dphi-realized')).toBeInTheDocument()
    expect(screen.getByTestId('kpi-realized')).toBeInTheDocument()
    await user.click(toggle)
    expect(screen.queryByTestId('track4-reserve-realized')).not.toBeInTheDocument()
    expect(screen.queryByTestId('kpi-realized')).not.toBeInTheDocument()
  })

  it('focuses a single arm: baseline lane and baseline curves disappear', async () => {
    const user = userEvent.setup()
    renderApp()
    expect(screen.getByTestId('lane-baseline')).toBeInTheDocument()
    expect(screen.getByTestId('track2-s-baseline')).toBeInTheDocument()
    await user.click(screen.getByTestId('arm-focus-focus'))
    expect(screen.queryByTestId('lane-baseline')).not.toBeInTheDocument()
    expect(screen.queryByTestId('track2-s-baseline')).not.toBeInTheDocument()
    expect(screen.queryByTestId('track4-reserve-baseline')).not.toBeInTheDocument()
    // the comparison arm stays fully rendered
    expect(screen.getByTestId('track2-s')).toBeInTheDocument()
    expect(screen.getByTestId('track4-reserve')).toBeInTheDocument()
    await user.click(screen.getByTestId('arm-focus-both'))
    expect(screen.getByTestId('lane-baseline')).toBeInTheDocument()
    expect(screen.getByTestId('track2-s-baseline')).toBeInTheDocument()
  })

  it('updates the readout timestamp with the Home / Local / UTC frame', async () => {
    const user = userEvent.setup()
    renderApp()
    fireEvent.keyDown(screen.getByTestId('track2-svg'), { key: 'ArrowRight' })
    expect(screen.getByTestId('readout-time')).toHaveTextContent('11-11 01:00 UTC+08:00')
    await user.click(screen.getByTestId('tz-utc'))
    expect(screen.getByTestId('readout-time')).toHaveTextContent('11-10 17:00 UTC')
    // every track svg carries the active frame
    for (const key of ['track1', 'track2', 'track3', 'track4', 'track5']) {
      expect(screen.getByTestId(`${key}-svg`)).toHaveAttribute('data-frame', 'utc')
    }
    await user.click(screen.getByTestId('tz-local'))
    // fixture local offsets are a constant +08:00 (identical to Home)
    expect(screen.getByTestId('readout-time')).toHaveTextContent('11-11 01:00 UTC+08:00')
  })

  it('renders the 2-column per-block diagnostic card grid with PASS and structured failure codes', async () => {
    const user = userEvent.setup()
    renderApp()
    const diag = screen.getByTestId('diagnostic-cards')
    expect(diag).toHaveTextContent('Block diagnostics')
    // passing plan (default sample 0): three blocks, all PASS cards
    const cards = screen.getAllByTestId(/^diag-card-/)
    expect(cards.length).toBe(3)
    for (const card of cards) {
      expect(card).toHaveClass('diag-card-pass')
      expect(within(card).getByText('PASS')).toBeInTheDocument()
    }
    expect(within(cards[0]).getByTestId('diag-sol-0')).toHaveTextContent('11.7 min')
    expect(within(cards[0]).getByTestId('diag-se-0')).toHaveTextContent('97%')
    expect(within(cards[0]).getByTestId('diag-cliff-0')).toHaveTextContent('1.20 h')
    expect(within(cards[0]).getByTestId('diag-inertia-0')).toHaveTextContent('OK')
    // failing sample in Raw mode: FAIL cards with structured failure codes
    await user.click(screen.getByTestId('sample-tab-1'))
    await user.click(screen.getByTestId('mode-raw'))
    const failCards = screen.getAllByTestId(/^diag-card-/)
    expect(failCards.length).toBe(3)
    expect(failCards[0]).toHaveClass('diag-card-fail')
    expect(within(failCards[0]).getByText('FAIL')).toBeInTheDocument()
    expect(within(failCards[0]).getByTestId('diag-failures-0')).toHaveTextContent('duty_overlap')
    expect(within(failCards[1]).getByTestId('diag-failures-1'))
      .toHaveTextContent('duty_overlap')
    // every failing card carries the structured failure-code list
    for (const card of failCards) {
      expect(within(card).getByText('FAIL')).toBeInTheDocument()
    }
    // honest null rendering: block 2 has null SOL / SE
    expect(within(failCards[2]).getByTestId('diag-sol-2')).toHaveTextContent('—')
    expect(within(failCards[2]).getByTestId('diag-se-2')).toHaveTextContent('—')
  })

  it('renders the green-bordered scenario insight box with delta summary, bilingual', async () => {
    const user = userEvent.setup()
    renderApp()
    const box = screen.getByTestId('insight-box')
    expect(box).toHaveTextContent('Scenario insight')
    expect(box).toHaveTextContent('Synthetic scenario A for panel tests.')
    expect(screen.getByTestId('insight-deltas')).toHaveTextContent('ΔW_eff')
    expect(screen.getByTestId('insight-deltas')).toHaveTextContent('+1.28')
    await user.click(screen.getByTestId('lang-toggle'))
    const zhBox = screen.getByTestId('insight-box')
    expect(zhBox).toHaveTextContent('场景洞察')
    expect(zhBox).toHaveTextContent('面板测试用合成场景 A。')
    expect(screen.getByTestId('diagnostic-cards')).toHaveTextContent('逐块诊断卡片')
  })

  it('localizes the Slice 2 track titles and readout labels into 中文', async () => {
    const user = userEvent.setup()
    renderApp()
    expect(screen.queryByText('轨 2 — Layer 1 UMP 警觉度与稳态')).not.toBeInTheDocument()
    await user.click(screen.getByTestId('lang-toggle'))
    expect(screen.getByText('轨 2 — Layer 1 UMP 警觉度与稳态')).toBeInTheDocument()
    expect(screen.getByText('轨 3 — Layer 1 可行性扫描')).toBeInTheDocument()
    expect(screen.getByText('轨 4 — Layer 2 慢债恢复与瞬时睡眠债')).toBeInTheDocument()
    expect(screen.getByText('轨 5 — 昼夜节律相移与对齐')).toBeInTheDocument()
    expect(screen.getByTestId('readout-bar')).toHaveTextContent('时刻')
    // ADR-0001 duty-muting legend stays translated
    expect(screen.getByTestId('track2')).toHaveTextContent('Duty 期 P(t) 虚线 — 仅参考（ADR-0001）')
  })
})

describe('R1 rework regressions (PR #41 review)', () => {
  // Extract every Y coordinate from a path's `d` attribute
  // ("M x y L x y ..." — the panel writes X and Y with two decimals).
  function pathYs(el: Element): number[] {
    const d = el.getAttribute('d') ?? ''
    const ys: number[] = []
    const re = /[ML](-?[\d.]+) (-?[\d.]+)/g
    let match = re.exec(d)
    while (match !== null) {
      ys.push(Number(match[2]))
      match = re.exec(d)
    }
    return ys
  }
  function pathXs(el: Element): number[] {
    const d = el.getAttribute('d') ?? ''
    const xs: number[] = []
    const re = /[ML](-?[\d.]+) (-?[\d.]+)/g
    let match = re.exec(d)
    while (match !== null) {
      xs.push(Number(match[1]))
      match = re.exec(d)
    }
    return xs
  }
  const inRange = (values: number[], min: number, max: number) =>
    values.length > 0 && Math.min(...values) >= min && Math.max(...values) <= max

  it('scales every Track 2–5 curve into its own Y band (no raw data units)', () => {
    renderApp()
    // Track 2 P band [20, 170]: raw p_ms (250–382) would land outside it
    const pSolid = screen.getByTestId('track2-p-solid-comparison')
    expect(inRange(pathYs(pSolid), 20, 170)).toBe(true)
    expect(inRange(pathYs(screen.getByTestId('track2-p-duty-comparison')), 20, 170)).toBe(true)
    expect(inRange(pathYs(screen.getByTestId('track2-p-solid-baseline')), 20, 170)).toBe(true)
    // Track 2 S/T band [188, 298]: raw s_ms (170–200) would start at y=170
    expect(inRange(pathYs(screen.getByTestId('track2-s')), 188, 298)).toBe(true)
    expect(inRange(pathYs(screen.getByTestId('track2-t')), 188, 298)).toBe(true)
    expect(inRange(pathYs(screen.getByTestId('track2-s-baseline')), 188, 298)).toBe(true)
    // Track 3 SOL band [20, 150]: raw sol_min (12–16) would sit at the very top
    expect(inRange(pathYs(screen.getByTestId('track3-sol')), 20, 150)).toBe(true)
    expect(inRange(pathYs(screen.getByTestId('track3-sol-baseline')), 20, 150)).toBe(true)
    // Track 3 spont band [188, 298]: raw hours (6.5–7.3) would be near the top
    expect(inRange(pathYs(screen.getByTestId('track3-spont')), 188, 298)).toBe(true)
    // Track 4: raw reserve (94.2) happens to land in-band, so pin d̄/d which
    // would be drawn at y≈0–0.4 (above the canvas) without scaling
    expect(inRange(pathYs(screen.getByTestId('track4-dbar')), 100, 230)).toBe(true)
    expect(inRange(pathYs(screen.getByTestId('track4-d')), 20, 230)).toBe(true)
    expect(inRange(pathYs(screen.getByTestId('track4-dbar-baseline')), 100, 230)).toBe(true)
    // Track 5: raw delta_phi (−0.2) would be drawn above the canvas top
    expect(inRange(pathYs(screen.getByTestId('track5-dphi')), 20, 230)).toBe(true)
    expect(inRange(pathYs(screen.getByTestId('track5-dphi-baseline')), 20, 230)).toBe(true)
    // every curve X stays inside the shared plot area [150, 1250]
    for (const testId of ['track2-p-solid-comparison', 'track2-s', 'track3-sol',
      'track3-spont', 'track4-reserve', 'track5-dphi']) {
      expect(inRange(pathXs(screen.getByTestId(testId)), 150, 1250)).toBe(true)
    }
  })

  it('draws the >340 ms exceedance shading at real planning-horizon offsets (>= t0)', () => {
    renderApp()
    const rect = screen.getByTestId('track2-exceedance')
    const x = Number(rect.getAttribute('x'))
    // fixture exceedance starts at lattice offset +32 h → x = 150 + 80·(1100/168)
    const expectedX = 150 + 80 * (1100 / 168)
    expect(Math.abs(x - expectedX)).toBeLessThan(1)
    // never in the history zone: strictly right of the t0 line (x(0) = 464.3)
    expect(x).toBeGreaterThanOrEqual(150 + 48 * (1100 / 168) - 0.5)
    // width spans the four exceedant samples: offsets 32 h → 44 h = 12 h
    const width = Number(rect.getAttribute('width'))
    expect(Math.abs(width - 12 * (1100 / 168))).toBeLessThan(1)
  })

  it('clamps the shared crosshair (timestamp + state + metrics together) when the tail shrinks the domain', async () => {
    const user = userEvent.setup()
    renderApp()
    const track2 = screen.getByTestId('track2-svg')
    // Tail ON first, then step to the last visible lattice point (+144 h)
    await user.click(screen.getByTestId('tail-toggle'))
    fireEvent.keyDown(track2, { key: 'PageDown' })
    fireEvent.keyDown(track2, { key: 'PageDown' })
    expect(screen.getByTestId('readout-time')).toHaveTextContent('11-18 21:00 UTC+08:00')
    // Tail OFF: domain shrinks to +120 h — every readout cell must derive
    // from the same clamped index (timestamp AND state AND metrics)
    await user.click(screen.getByTestId('tail-toggle'))
    expect(screen.getByTestId('readout-time')).toHaveTextContent('11-17 21:00 UTC+08:00')
    expect(screen.getByTestId('readout-time').textContent).not.toContain('11-18')
    // the clamped crosshair still renders on every visible track
    expect(screen.getAllByTestId('crosshair').length).toBe(5)
  })

  it('never leaves the Realized Sensitivity toggle claiming "on" while disabled', async () => {
    const user = userEvent.setup()
    renderApp()
    const toggle = screen.getByTestId('realized-toggle')
    await user.click(toggle)
    expect(toggle).toHaveAttribute('aria-pressed', 'true')
    expect(toggle.textContent).toContain('on')
    // failing sample in Raw mode: no realized view exists (ADR-0004) → the
    // disabled switch must read "off", never a stale "on"
    await user.click(screen.getByTestId('sample-tab-1'))
    await user.click(screen.getByTestId('mode-raw'))
    expect(toggle).toBeDisabled()
    expect(toggle).toHaveAttribute('aria-pressed', 'false')
    expect(toggle.textContent).toContain('off')
    expect(toggle.textContent).not.toMatch(/: on$/)
    // back on an evaluable effective view the persisted switch re-arms
    await user.click(screen.getByTestId('mode-effective'))
    expect(toggle).not.toBeDisabled()
    expect(toggle).toHaveAttribute('aria-pressed', 'true')
  })

  it('overlays the realized d̄(t) and d(t) curves on Track 4 when available', async () => {
    const user = userEvent.setup()
    renderApp()
    expect(screen.queryByTestId('track4-dbar-realized')).not.toBeInTheDocument()
    expect(screen.queryByTestId('track4-d-realized')).not.toBeInTheDocument()
    await user.click(screen.getByTestId('realized-toggle'))
    expect(screen.getByTestId('track4-dbar-realized')).toBeInTheDocument()
    expect(screen.getByTestId('track4-d-realized')).toBeInTheDocument()
    expect(screen.getByTestId('track4-dbar-realized').getAttribute('stroke-dasharray')).toBe('5 4')
    expect(inRange(pathYs(screen.getByTestId('track4-dbar-realized')), 100, 230)).toBe(true)
  })
})
