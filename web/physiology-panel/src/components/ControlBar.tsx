/**
 * View control bar (Slice 2): comparison arm, Raw vs Effective, Home/Local/
 * UTC timezone frame, 144 h Tail, five per-track visibility switches, the
 * dual-arm overlay vs single-arm focus toggle, and the Realized Sensitivity
 * overlay toggle (curves + KPIs sync with it).
 */
import type { ArmMeta, PanelScenario, TimezoneFrame, TrackKey } from '../types'
import type { TFunc } from '../i18n'
import type { ViewMode } from '../PhysiologyPanelApp'

const TRACK_KEYS: TrackKey[] = [1, 2, 3, 4, 5]

export function ControlBar({ arms, comparisonArms, arm, onArm, mode, onMode, frame,
                             onFrame, tailOn, onTail, rawAvailable, scenario,
                             trackVisible, onTrack, armFocus, onArmFocus,
                             realizedOn, onRealized, realizedAvailable, t }: {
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
  trackVisible: Record<TrackKey, boolean>
  onTrack: (key: TrackKey) => void
  armFocus: 'both' | 'focus'
  onArmFocus: (focus: 'both' | 'focus') => void
  realizedOn: boolean
  onRealized: (on: boolean) => void
  realizedAvailable: boolean
  t: TFunc
}) {
  return (
    <div className="controlbar card" data-testid="control-bar" aria-label={t('controlBarLabel')}>
      {comparisonArms.length > 0 && <label className="control control-select">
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
      </label>}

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

      {comparisonArms.length > 0 && <div className="control" role="group" aria-label={t('armFocusLabel')}>
        <span className="control-label">{t('armFocusLabel')}</span>
        <div className="segmented">
          <button
            type="button"
            className={armFocus === 'both' ? 'seg seg-active' : 'seg'}
            data-testid="arm-focus-both"
            aria-pressed={armFocus === 'both'}
            onClick={() => onArmFocus('both')}
          >
            {t('armFocusBoth')}
          </button>
          <button
            type="button"
            className={armFocus === 'focus' ? 'seg seg-active' : 'seg'}
            data-testid="arm-focus-focus"
            aria-pressed={armFocus === 'focus'}
            onClick={() => onArmFocus('focus')}
          >
            {t('armFocusFocus')}
          </button>
        </div>
      </div>}

      <button
        type="button"
        className={realizedOn && realizedAvailable ? 'tail-toggle realized-on' : 'tail-toggle'}
        data-testid="realized-toggle"
        aria-pressed={realizedOn && realizedAvailable}
        disabled={!realizedAvailable}
        title={realizedAvailable ? undefined : t('noRealizedView')}
        onClick={() => onRealized(!realizedOn)}
      >
        {/* a disabled (unavailable) switch never claims to be "on" (R1) */}
        {t('realizedLabel')}: {realizedOn && realizedAvailable ? t('realizedOn') : t('realizedOff')}
      </button>

      <div className="control" role="group" aria-label={t('tracksLabel')}>
        <span className="control-label">{t('tracksLabel')}</span>
        <div className="track-switches">
          {TRACK_KEYS.map((key) => (
            <button
              key={key}
              type="button"
              className={trackVisible[key]
                ? 'track-switch track-switch-on'
                : 'track-switch'}
              data-testid={`track-toggle-${key}`}
              aria-pressed={trackVisible[key]}
              onClick={() => onTrack(key)}
            >
              {t(`trackShort${key}` as `trackShort${TrackKey}`)}
            </button>
          ))}
        </div>
      </div>

      <span className="control-scenario-meta">
        {scenario.label} · {scenario.home_timezone}
      </span>
    </div>
  )
}
