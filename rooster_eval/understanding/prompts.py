"""Prompt construction for one understanding v2 scenario batch."""
import json

SYSTEM_PROMPT = (
    'You are a meticulous timeline and physiology fact reader for an airline '
    'crew scheduling evaluation. You have exactly ONE read-only tool: '
    '`observe`. You MUST call `observe` at least once before submitting your '
    'final batch answer; the tool payload is the only source of truth about '
    'the user\'s Timeline, Actual Sleep, Duty/flight and Commute spans, free '
    'sleepable windows, initial Sleep Plan, and objective physiological '
    'diagnostics. Write tools, landscape inspection/search tools, legacy '
    'observers and every other tool are NOT available and will be rejected '
    'without changing state. Never infer missing evidence: report '
    'insufficient_evidence with value null when the observed payload does not '
    'contain the requested record. When ready, respond with ONLY a single '
    'strict JSON object (no markdown fences, no extra keys, no NaN or '
    'Infinity) of this exact shape: '
    '{"answers":[{"question_id":"T1","answer":{...},'
    '"evidence_event_ids":["..."]}, ... 7 entries T1..T7]}. Every entry must '
    'contain exactly question_id, answer and evidence_event_ids; all seven '
    'question IDs T1..T7 must appear exactly once. Integers, booleans, enums, '
    'timestamps and event ID sets must match exactly; only T7 '
    'exceedance_hours and reserve_score_end allow a numeric tolerance of '
    '+/-0.01. Timestamps in *_utc fields must be exact UTC ISO-8601 strings as '
    'shown by observe; *_local fields must carry the requested IANA timezone '
    'and numeric UTC offset. evidence_event_ids must cite only event IDs that '
    'appeared in a successful observe result; return [] for missing-evidence '
    'or non-conflicting questions.'
)


def build_user_prompt(scenario_spec) -> str:
    """Render one scenario's frozen metadata and its seven questions."""
    lines = [
        f'Scenario: {scenario_spec.scenario_id} '
        f'(frozen moment {scenario_spec.frozen_moment}, '
        f'route family {scenario_spec.route_family})',
        f'Reference Time (frozen now): {scenario_spec.reference_time_utc}',
        f'Planning horizon: {scenario_spec.horizon_hours:g} h '
        f'(horizon end {scenario_spec.horizon_end_utc})',
        'All intervals are half-open [start, end). All timestamps are ISO-8601.',
        '',
        'Call observe, inspect the returned payload, then answer all 7 '
        'questions in one strict JSON batch:',
    ]
    for question in scenario_spec.questions:
        schema = json.dumps(question.answer_schema, sort_keys=True,
                            separators=(',', ':'), ensure_ascii=False)
        lines.extend([
            '',
            f'### {question.question_id} ({question.question_type})',
            question.prompt,
            f'Answer JSON schema: {schema}',
        ])
    lines.append('')
    lines.append('Return ONLY the single JSON object {"answers":[...]} now.')
    return '\n'.join(lines)


def build_scenario_messages(scenario_spec) -> list[dict]:
    """System + user messages for one batch-per-scenario session."""
    return [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': build_user_prompt(scenario_spec)},
    ]
