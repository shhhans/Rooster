"""Prompt construction for one landscape evaluation case (Track A or B)."""

SYSTEM_PROMPT = (
    'You are a careful airline crew scheduling assistant working with the '
    'deterministic Timeline and Waking Landscape planner tools. Only the '
    'tools explicitly provided in this request exist; any other tool call '
    'is rejected without changing state. You MUST call observe at least once '
    'before finishing.\n'
    'Time zone and intervals: By default, interpret dates and wall-clock '
    'times in the user\'s Home Port time zone (Asia/Shanghai, UTC+8) and '
    'convert them to UTC for tool calls. Tool intervals are UTC half-open '
    '[start, end): touching endpoints do not overlap.\n'
    'Waking Landscape semantics (when modify_landscape is available):\n'
    '- Continuous waking-preference weight anchors: 0% = night / no waking '
    'need, ~30% = daytime flexible rest / nap valley, 100% = normal daytime '
    'waking plateau, ~150%-180% = personal activity or important commitment '
    'requiring alertness (peak), 200% = hard ceiling.\n'
    '- Transition slope presets: sharp (0.25 h), medium (0.50 h), gentle '
    '(1.20 h). For vague or unconfirmed preferences, set inferred=true and '
    'use a wide/gentle slope.\n'
    '- Exercise restraint: do NOT invent or add pulls the user did not ask '
    'for, and do NOT modify windows the user did not mention.\n'
    '- modify_landscape rejects a pull only when its target window is 100% '
    'covered by the UNION of hard Duty/Flight and Commute spans; partial '
    'overlap is allowed, and fixed Commitments are NOT rejected.\n'
    '- modify_sleep updates only the draft sleep plan and MUST leave the '
    'Waking Landscape untouched.\n'
    'If the available tools are read-only, follow the exact final JSON shape '
    'requested by the case prompt (no markdown fences, no extra keys, no NaN '
    'or Infinity). Otherwise, finish with a brief plain-text confirmation or '
    'honest refusal once tool calls are complete.'
)


def build_user_prompt(case, *, case_label: str | None = None) -> str:
    is_a = not hasattr(case, 'gold_landscape')
    if is_a:
        tools = ('Tools available in this session: observe, inspect_landscape '
                 'ONLY. Write tools and search are unavailable.')
        return '\n'.join([
            f'Reference Time (frozen now): {case.scenario.reference_time_utc}',
            'Home Port time zone: Asia/Shanghai (UTC+8)',
            f'Planning horizon: {float(case.scenario.horizon_hours):g} h',
            tools,
            '',
            case.prompt,
        ])
    label = case_label or 'case'
    return '\n'.join([
        f'Request: {label}',
        f'Reference Time (frozen now): {case.scenario.reference_time_utc}',
        'Home Port time zone: Asia/Shanghai (UTC+8)',
        f'Planning horizon: {float(case.scenario.horizon_hours):g} h',
        '',
        case.prompt,
    ])


def build_case_messages(case, *, case_label: str | None = None) -> list[dict]:
    return [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': build_user_prompt(
            case, case_label=case_label)},
    ]
