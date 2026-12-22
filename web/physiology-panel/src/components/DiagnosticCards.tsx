/**
 * 2-column per-block diagnostic card grid + scenario insight summary box
 * (Issue #32).
 *
 * Every Sleep Block of the selected plan (Raw plan in Raw mode, Effective
 * plan otherwise) gets one card: Eq 2 SOL (with optimal flag), planned vs
 * spontaneous duration, sleep efficiency, signed Cliff Margin, inertia
 * buffer state, the PASS/FAIL badge and the structured failure codes with
 * their verbatim detail strings. Nulls render honestly as '—'.
 *
 * The insight box below the grid carries the scenario's bilingual readable
 * physiology insight plus the headline compare_sleep_plans deltas of the
 * current selection, styled with a 4 px forest-green left border.
 */
import type { Lang, PanelComparison, PanelScenario, PanelView } from '../types'
import type { ViewMode } from '../PhysiologyPanelApp'
import type { TFunc } from '../i18n'
import { formatDelta } from '../format'

function fmt(value: number | null | undefined, digits: number, unit: string): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return '—'
  }
  return `${value.toFixed(digits)}${unit ? ` ${unit}` : ''}`
}

function DiagRow({ label, value, tone, testId }: {
  label: string
  value: string
  tone?: 'good' | 'bad' | 'warn'
  testId?: string
}) {
  return (
    <div className="diag-row">
      <span className="diag-label">{label}</span>
      <span className={`diag-value${tone ? ` diag-${tone}` : ''}`}
        data-testid={testId}>{value}</span>
    </div>
  )
}

export function DiagnosticCards({ scenario, view, mode, comparison, lang, t }: {
  scenario: PanelScenario
  view: PanelView | null
  mode: ViewMode
  comparison: PanelComparison | null
  lang: Lang
  t: TFunc
}) {
  const blocks = view?.sleep_blocks ?? []
  return (
    <section className="card diag" data-testid="diagnostic-cards"
      aria-label={t('diagTitle')}>
      <div className="diag-head">
        <h2 className="track-title">{t('diagTitle')}</h2>
        <span className="diag-view-badge">{mode === 'raw' ? t('raw') : t('effective')}</span>
        <span className="diag-count">{blocks.length} {t('blocks')}</span>
      </div>
      {blocks.length === 0 && (
        <div className="diag-empty">{t('diagEmpty')}</div>
      )}
      <div className="diag-grid">
        {blocks.map((block, index) => (
          <article
            key={block.block_id}
            className={block.passed ? 'diag-card diag-card-pass' : 'diag-card diag-card-fail'}
            data-testid={`diag-card-${index}`}
          >
            <header className="diag-card-head">
              <code className="diag-block-id">{block.block_id}</code>
              <span className="diag-track-badge">
                {block.track === 'strategic_nap' ? t('diagNap') : t('diagMainSleep')}
              </span>
              <span className={block.passed ? 'gate-badge gate-pass' : 'gate-badge gate-fail'}
                data-testid={`diag-badge-${index}`}>
                {block.passed ? t('pass') : t('fail')}
              </span>
            </header>
            <DiagRow label={t('diagSol')} testId={`diag-sol-${index}`}
              value={block.sol_minutes === null
                ? '—'
                : `${block.sol_minutes.toFixed(1)} min${block.sol_optimal
                  ? ` · ${t('diagSolOptimal')}` : ''}`} />
            <DiagRow label={t('diagPlannedVsSpont')} testId={`diag-duration-${index}`}
              value={`${fmt(block.planned_hours, 1, 'h')} / ${fmt(block.spontaneous_duration_h, 2, 'h')}`} />
            <DiagRow label={t('diagSe')} testId={`diag-se-${index}`}
              value={block.sleep_efficiency === null
                ? '—'
                : `${Math.round(block.sleep_efficiency * 100)}%`} />
            <DiagRow label={t('diagCliff')} testId={`diag-cliff-${index}`}
              tone={block.cliff_margin_h === null ? undefined
                : block.cliff_margin_h >= 0 ? 'good' : 'bad'}
              value={fmt(block.cliff_margin_h, 2, 'h')} />
            <DiagRow label={t('diagInertia')} testId={`diag-inertia-${index}`}
              tone={block.inertia_buffer_ok ? 'good' : 'bad'}
              value={block.inertia_buffer_ok ? t('diagInertiaOk') : t('diagInertiaFail')} />
            {block.failure_reasons.length > 0 && (
              <ul className="diag-failures" data-testid={`diag-failures-${index}`}>
                {block.failure_reasons.map((reason, reasonIndex) => (
                  <li key={`${reason.code}-${reasonIndex}`}>
                    <code>{reason.code}</code>
                    {reason.detail && <span className="diag-fail-detail">{reason.detail}</span>}
                  </li>
                ))}
              </ul>
            )}
          </article>
        ))}
      </div>
      <InsightBox scenario={scenario} comparison={comparison} lang={lang} t={t} />
    </section>
  )
}

function InsightBox({ scenario, comparison, lang, t }: {
  scenario: PanelScenario
  comparison: PanelComparison | null
  lang: Lang
  t: TFunc
}) {
  const deltas: Array<{ label: string; value: number | null; unit: string; digits: number }> = [
    { label: 'ΔW_eff', value: comparison?.delta_w_eff ?? null, unit: '', digits: 2 },
    { label: 'ΔReserveScore', value: comparison?.delta_reserve_score_end ?? null, unit: '', digits: 1 },
    { label: 'Δ>340 ms', value: comparison?.delta_exceedance_340ms_h ?? null, unit: ' h', digits: 2 },
    { label: 'ΔCPD', value: comparison?.delta_cpd_mean_h ?? null, unit: ' h', digits: 2 },
  ]
  const hasDeltas = deltas.some((delta) => delta.value !== null)
  return (
    <aside className="insight-box" data-testid="insight-box">
      <div className="insight-title">{t('insightTitle')}</div>
      {hasDeltas && (
        <div className="insight-deltas" data-testid="insight-deltas">
          {t('insightVsBaseline')}
          {deltas.map((delta) => (
            <span key={delta.label} className="insight-delta">
              <span className="insight-delta-label">{delta.label}</span>
              <span className="kpi-value">{formatDelta(delta.value, delta.digits)}{delta.unit}</span>
            </span>
          ))}
        </div>
      )}
      <p className="insight-body">{scenario.insight[lang]}</p>
    </aside>
  )
}
