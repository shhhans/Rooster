/** Top bar: title, read-only snapshot meta, EN / 中文 toggle (default EN). */
import type { PanelData, Lang } from '../types'
import type { TFunc } from '../i18n'
import { formatStamp } from '../format'

export function TopBar({ panel, lang, onToggleLang, t }: {
  panel: PanelData
  lang: Lang
  onToggleLang: () => void
  t: TFunc
}) {
  const mode = panel.source.mode ?? '—'
  const model = panel.source.model ?? panel.source.kind
  return (
    <header className="topbar card">
      <div className="topbar-titles">
        <h1 className="topbar-title">{t('panelTitle')}</h1>
        <div className="topbar-subtitle">{t('panelSubtitle')}</div>
        <div className="topbar-meta" data-testid="snapshot-meta">
          {t('snapshotMeta', mode, model, panel.source.unit_count,
            formatStamp(panel.source.snapshot_time_utc, lang))}
        </div>
      </div>
      <button
        type="button"
        className="lang-toggle"
        data-testid="lang-toggle"
        onClick={onToggleLang}
        aria-pressed={lang === 'zh'}
      >
        {t('languageToggle')}
      </button>
    </header>
  )
}
