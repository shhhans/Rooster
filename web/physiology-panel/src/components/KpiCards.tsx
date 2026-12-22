/** Side-by-side KPI cards (baseline vs comparison) + compare_sleep_plans delta card. */
import type { PanelComparison, PanelKpis, PanelRun, PanelView, RealizedKpis } from '../types'
import type { TFunc } from '../i18n'
import { formatDelta, formatHours } from '../format'

function kpiRows(t: TFunc, kpis: PanelKpis | null): Array<{ label: string, value: string }> {
  if (!kpis) {
    return []
  }
  // Compact single-unit format per the visual reference: "278.5 / 366.2 /
  // 387.2 ms" — the unit rides at the tail, never orphaned onto its own line.
  const ms = (value: number | null | undefined) =>
    value === null || value === undefined || !Number.isFinite(value) ? '—' : value.toFixed(1)
  return [
    {
      label: t('kpiSleepBlocks'),
      value: `${kpis.block_count} ${t('blocks')} / ${formatHours(kpis.total_sleep_h)}`,
    },
    { label: t('kpiWeff'), value: kpis.w_eff === null ? '—' : kpis.w_eff.toFixed(2) },
    {
      label: t('kpiReserve'),
      value: `${kpis.reserve_score_end === null ? '—' : kpis.reserve_score_end.toFixed(1)}`
        + ` (d_bar ${kpis.d_bar_end === null ? '—' : kpis.d_bar_end.toFixed(4)})`,
    },
    {
      label: t('kpiPvt'),
      value: `${ms(kpis.pvt_mean_ms)} / ${ms(kpis.pvt_p95_ms)} / ${ms(kpis.pvt_max_ms)} ms`,
    },
    { label: t('kpiExceed'), value: formatHours(kpis.exceedance_340ms_h, 2) },
    { label: t('kpiOffDutyAwake'), value: formatHours(kpis.off_duty_awake_h) },
    { label: t('kpiCpd'), value: kpis.cpd_mean_h === null ? '—' : `${kpis.cpd_mean_h.toFixed(3)} h` },
  ]
}

export function KpiCards({ baselineView, view, comparison, baselineArmLabel,
                           comparisonArmLabel, run, realizedKpis, hasComparisonArm = true, t }: {
  baselineView: PanelView | null
  view: PanelView | null
  comparison: PanelComparison | null
  baselineArmLabel: string
  comparisonArmLabel: string
  run: PanelRun | undefined
  /** Realized Sensitivity KPIs, shown only while the overlay is on. */
  realizedKpis: RealizedKpis | null
  hasComparisonArm?: boolean
  t: TFunc
}) {
  const baselineKpis = baselineView?.kpis ?? null
  const kpis = view?.kpis ?? null
  const deltas: Array<{ label: string, key: keyof PanelComparison, better: 'higher' | 'lower', digits: number, unit: string }> = comparison
    ? [
        { label: 'ΔW_eff', key: 'delta_w_eff', better: 'higher', digits: 2, unit: '' },
        { label: 'Δd_bar (end)', key: 'delta_d_bar_end', better: 'lower', digits: 4, unit: '' },
        { label: 'ΔReserveScore', key: 'delta_reserve_score_end', better: 'higher', digits: 1, unit: '' },
        { label: 'Δ>340 ms', key: 'delta_exceedance_340ms_h', better: 'lower', digits: 2, unit: ' h' },
        { label: 'ΔPVT P95', key: 'delta_pvt_p95_ms', better: 'lower', digits: 1, unit: ' ms' },
      ]
    : []
  return (
    <section className="kpi-row" data-testid="kpi-cards" aria-label={t('kpiValidity')}>
      <div className="card kpi-card" data-testid="kpi-baseline">
        <div className="kpi-card-head">
          <span className="arm-chip arm-baseline">{baselineArmLabel}</span>
          {baselineView && (
            <span className={baselineView.validity_gate.passed ? 'gate-badge gate-pass' : 'gate-badge gate-fail'}>
              {baselineView.validity_gate.passed ? t('pass') : t('fail')}
            </span>
          )}
        </div>
        {kpiRows(t, baselineKpis).map((row) => (
          <div key={row.label} className="kpi-line">
            <span className="kpi-label">{row.label}</span>
            <span className="kpi-value">{row.value}</span>
          </div>
        ))}
      </div>

      {hasComparisonArm && <div className="card kpi-card" data-testid="kpi-comparison">
        <div className="kpi-card-head">
          <span className="arm-chip arm-comparison">{comparisonArmLabel}</span>
          {view && (
            <span className={view.validity_gate.passed ? 'gate-badge gate-pass' : 'gate-badge gate-fail'}>
              {view.validity_gate.passed ? t('pass') : t('fail')}
            </span>
          )}
          {run?.used_fallback && view && mode_uses_fallback(view) && (
            <span className="fallback-badge" data-testid="fallback-badge">{t('fallbackBadge')}</span>
          )}
        </div>
        {kpiRows(t, kpis).map((row) => (
          <div key={row.label} className="kpi-line">
            <span className="kpi-label">{row.label}</span>
            <span className="kpi-value">{row.value}</span>
          </div>
        ))}
        {realizedKpis && (
          <div className="kpi-realized" data-testid="kpi-realized">
            <div className="kpi-realized-head">{t('realizedLabel')}</div>
            <div className="kpi-line">
              <span className="kpi-label">{t('kpiWeff')}</span>
              <span className="kpi-value">{realizedKpis.w_eff === null ? '—' : realizedKpis.w_eff.toFixed(2)}</span>
            </div>
            <div className="kpi-line">
              <span className="kpi-label">{t('kpiReserve')}</span>
              <span className="kpi-value">{realizedKpis.reserve_score_end === null
                ? '—' : realizedKpis.reserve_score_end.toFixed(1)}</span>
            </div>
            <div className="kpi-line">
              <span className="kpi-label">{t('kpiExceed')}</span>
              <span className="kpi-value">{formatHours(realizedKpis.exceedance_340ms_h, 2)}</span>
            </div>
            <div className="kpi-line">
              {/* R1: label must match the shown fields — only the mean is
                  guaranteed on the realized view; P95 rides along when the
                  snapshot provides it */}
              <span className="kpi-label">
                {t('kpiPvtMean')}
                {realizedKpis.pvt_p95_ms !== null && realizedKpis.pvt_p95_ms !== undefined
                  ? ` / ${t('kpiPvtP95')}` : ''}
              </span>
              <span className="kpi-value">
                {realizedKpis.pvt_mean_ms === null ? '—' : `${realizedKpis.pvt_mean_ms.toFixed(1)} ms`}
                {realizedKpis.pvt_p95_ms !== null && realizedKpis.pvt_p95_ms !== undefined
                  ? ` / ${realizedKpis.pvt_p95_ms.toFixed(1)} ms` : ''}
              </span>
            </div>
          </div>
        )}
      </div>}

      {hasComparisonArm && <div className="card kpi-card kpi-delta" data-testid="kpi-delta">
        <div className="kpi-card-head">
          <span className="arm-chip arm-delta">{t('deltaCardTitle')}</span>
        </div>
        {comparison ? (
          deltas.map((delta) => {
            const value = comparison[delta.key] as number | null
            const tone = value === null || Math.abs(value) < 5e-9
              ? 'delta-neutral'
              : (delta.better === 'higher' ? value > 0 : value < 0)
                ? 'delta-good'
                : 'delta-bad'
            return (
              <div key={delta.label} className="kpi-line">
                <span className="kpi-label">{delta.label}</span>
                <span className={`kpi-value ${tone}`}>
                  {formatDelta(value, delta.digits)}{value === null ? '' : delta.unit}
                </span>
              </div>
            )
          })
        ) : (
          <div className="kpi-line"><span className="kpi-value">—</span></div>
        )}
      </div>}
    </section>
  )
}

function mode_uses_fallback(view: PanelView): boolean {
  return view.kind === 'effective'
}
