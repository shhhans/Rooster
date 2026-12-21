/** View control bar: arm select, Raw vs Effective, timezone frame, 144 h Tail. */
import type { ArmMeta, PanelScenario, TimezoneFrame } from '../types'
import type { TFunc } from '../i18n'
import type { ViewMode } from '../PhysiologyPanelApp'

export function ControlBar({ arms, comparisonArms, arm, onArm, mode, onMode, frame,
                             onFrame, tailOn, onTail, rawAvailable, scenario, t }: {
  arms: Record<string, ArmMeta>
  comparisonArms: string[]
  arm: string
  onArm: (arm: string) => void
  mode: ViewMode
  onMode: (mode: ViewMode) => void
  frame: TimezoneFrame
  onFrame: (frame: TimezoneFrame) => void
  tailOn: boolean
  onTail: (on: boolean) => void
  rawAvailable: boolean
  scenario: PanelScenario
  t: TFunc
}) {
  return (
    <div className="controlbar card" data-testid="control-bar" aria-label={t('controlBarLabel')}>
      <label className="control control-select">
        <span className="control-label">{t('armLabel')}</span>
        <select
          value={arm}
          data-testid="arm-select"
          aria-label={t('armLabel')}
          onChange={(event) => onArm(event.target.value)}
        >
          {comparisonArms.map((name) => (
            <option key={name} value={name}>{arms[name]?.label ?? name}</option>
          ))}
        </select>
      </label>

      <div className="control" role="group" aria-label={t('viewModeLabel')}>
        <span className="control-label">{t('viewModeLabel')}</span>
        <div className="segmented">
          <button
            type="button"
            className={mode === 'raw' ? 'seg seg-active' : 'seg'}
            data-testid="mode-raw"
            aria-pressed={mode === 'raw'}
            disabled={!rawAvailable}
            title={rawAvailable ? undefined : t('noRawPlan')}
            onClick={() => onMode('raw')}
          >
            {t('raw')}
          </button>
          <button
            type="button"
            className={mode === 'effective' ? 'seg seg-active' : 'seg'}
            data-testid="mode-effective"
            aria-pressed={mode === 'effective'}
            onClick={() => onMode('effective')}
          >
            {t('effective')}
          </button>
        </div>
      </div>

      <div className="control" role="group" aria-label={t('timezoneLabel')}>
        <span className="control-label">{t('timezoneLabel')}</span>
        <div className="segmented">
          {(['home', 'local', 'utc'] as TimezoneFrame[]).map((option) => (
            <button
              key={option}
              type="button"
              className={frame === option ? 'seg seg-active' : 'seg'}
              data-testid={`tz-${option}`}
              aria-pressed={frame === option}
              onClick={() => onFrame(option)}
            >
              {option === 'home' ? t('tzHome') : option === 'local' ? t('tzLocal') : t('tzUTC')}
            </button>
          ))}
        </div>
      </div>

      <button
        type="button"
        className={tailOn ? 'tail-toggle tail-on' : 'tail-toggle'}
        data-testid="tail-toggle"
        aria-pressed={tailOn}
        onClick={() => onTail(!tailOn)}
      >
        {t('tailLabel')}: {tailOn ? t('tailOn') : t('tailOff')}
      </button>

      <span className="control-scenario-meta">
        {scenario.label} · {scenario.home_timezone}
      </span>
    </div>
  )
}
