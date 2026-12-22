/** Top Eva A–F scenario pill switcher (forest-green active pill). */
import type { PanelScenario } from '../types'
import type { TFunc } from '../i18n'

export function ScenarioPills({ scenarios, activeIndex, onSelect, t }: {
  scenarios: PanelScenario[]
  activeIndex: number
  onSelect: (index: number) => void
  t: TFunc
}) {
  return (
    <nav
      className="scenario-pills card"
      aria-label={t('scenarioPickerLabel')}
      data-testid="scenario-pills"
    >
      {scenarios.map((scenario, index) => (
        <button
          key={scenario.scenario_id}
          type="button"
          className={index === activeIndex ? 'pill pill-active' : 'pill'}
          aria-pressed={index === activeIndex}
          data-testid={`scenario-pill-${index}`}
          title={scenario.insight.en}
          onClick={() => onSelect(index)}
        >
          {scenario.name}
          <span className="pill-sub">{scenario.route_family ?? ''}</span>
        </button>
      ))}
    </nav>
  )
}
