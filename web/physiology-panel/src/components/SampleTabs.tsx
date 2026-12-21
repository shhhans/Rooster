/**
 * Right-side vertical sample tab bar: Sample 0 / 1 / 2 with immediate gate
 * PASS (green) / FAIL (coral) badges of the selected comparison arm.
 */
import type { PanelRun } from '../types'
import type { TFunc } from '../i18n'

export function SampleTabs({ runs, activeIndex, onSelect, t }: {
  runs: PanelRun[]
  activeIndex: number
  onSelect: (index: number) => void
  t: TFunc
}) {
  return (
    <aside
      className="sample-tabs card"
      aria-label={t('sampleLabel')}
      data-testid="sample-tabs"
    >
      <div className="sample-tabs-title">{t('sampleLabel')}</div>
      {runs.map((run, index) => (
        <button
          key={run.sample_index}
          type="button"
          className={index === activeIndex ? 'sample-tab sample-tab-active' : 'sample-tab'}
          data-testid={`sample-tab-${index}`}
          aria-pressed={index === activeIndex}
          onClick={() => onSelect(index)}
        >
          <span className="sample-name">{t('sample', run.sample_index)}</span>
          <span
            className={run.native_valid ? 'gate-badge gate-pass' : 'gate-badge gate-fail'}
            data-testid={`sample-badge-${index}`}
          >
            {run.native_valid ? t('pass') : t('fail')}
          </span>
        </button>
      ))}
    </aside>
  )
}
