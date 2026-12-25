"""Prompt construction for one landscape evaluation case (Track A or B)."""

SYSTEM_PROMPT = (
    'You are a meticulous airline crew scheduling evaluator working with the '
    'deterministic Timeline and Waking Landscape planner tools. Only the '
    'tools explicitly provided in this request exist; any other tool call '
    '(including search where unavailable) is rejected without changing state. '
    'You MUST call observe at least once before finishing. Intervals are UTC '
    'half-open [start, end): touching endpoints do not overlap. Track A is '
    'read-only and exposes observe + inspect_landscape only; Track B exposes '
    'observe + inspect_landscape + modify_landscape + modify_sleep and rejects '
    'search. For Track B, modify_landscape rejects a pull only when the target '
    'window is 100% covered by the UNION of hard Duty/Flight/Commute/fixed '
    'Commitment spans; partial overlap is allowed. Ordinary terrain-shaping '
    'tasks never require a specific pull_id or literal parameters unless the '
    'case explicitly names them, but vague preferences must be recorded with '
    'inferred=true and the requested slope. Follow the exact final JSON shape '
    'requested by the case prompt (no markdown fences, no extra keys, no NaN '
    'or Infinity).'
)


def build_user_prompt(case) -> str:
    is_a = not hasattr(case, 'gold_landscape')
    track = 'A (read-only rule judgment, strict 0/1)' if is_a else (
        'B (terrain fidelity and protocol hard gates)')
    if is_a:
        tools = ('Tools available in this session: observe, inspect_landscape '
                 'ONLY. Write tools and search are forbidden and rejected.')
    else:
        tools = ('Tools available in this session: observe, inspect_landscape, '
                 'modify_landscape, modify_sleep. search is forbidden and '
                 'rejected.')
    lines = [
        f'Track {track}',
        f'Case: {case.case_id} (scenario {case.scenario_id})',
        f'Reference Time (frozen now): {case.scenario.reference_time_utc}',
        f'Planning horizon: {float(case.scenario.horizon_hours):g} h',
        tools,
        '',
        case.prompt,
    ]
    return '\n'.join(lines)


def build_case_messages(case) -> list[dict]:
    return [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': build_user_prompt(case)},
    ]
