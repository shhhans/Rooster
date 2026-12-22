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
import { render, screen, within } from '@testing-library/react'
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
    const svg = screen.getByTestId('track1-svg')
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
      screen.getByTestId('layer-lane-bases').querySelectorAll('rect'))
      .filter((rect) => rect.getAttribute('fill') === '#FFFFFF')
    expect(whiteFrames.length).toBeGreaterThanOrEqual(4)
    // the four advertised shadings live in the shading layer, on top of the
    // frames and strictly below the bars layer
    const shading = screen.getByTestId('layer-zone-shading')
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
    // the tail zone must live in layer-zone-shading (between the lane bases
    // and the bars), never behind the opaque lane frames
    const shading = screen.getByTestId('layer-zone-shading')
    const tail = within(shading).getByTestId('zone-tail')
    expect(tail).toBeInTheDocument()
    expect(tail.getAttribute('fill-opacity')).toBe('0.6')
    const svg = screen.getByTestId('track1-svg')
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
    expect(screen.getByTestId('zone-tail')).toBeInTheDocument()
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
    expect(screen.getByTestId('track1')).toHaveTextContent('Track 1 — Schedule & Sleep Swimlanes')
    expect(screen.getAllByTestId(/^duty-block-/).length).toBeGreaterThanOrEqual(2)
    expect(screen.getAllByTestId(/^commitment-block-/).length).toBe(1)
    expect(screen.getAllByTestId(/^actual-sleep-/).length).toBe(2)
    expect(screen.getAllByTestId(/^baseline-sleep-block-/).length).toBeGreaterThanOrEqual(2)
    expect(screen.getAllByTestId(/^comparison-sleep-block-/).length).toBeGreaterThanOrEqual(2)
    expect(screen.getByTestId('reference-line')).toBeInTheDocument()
    expect(screen.getByTestId('zone-history')).toBeInTheDocument()
    expect(screen.getAllByTestId('shading-daytime').length).toBeGreaterThan(0)
    expect(screen.getAllByTestId('shading-dual-gate').length).toBeGreaterThan(0)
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
