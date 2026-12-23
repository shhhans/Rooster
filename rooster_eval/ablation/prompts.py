"""Prompt construction for the LLM planner arms.

Both LLM arms receive the same frozen 120 h planner view (history + immovable
roster + profile -- never the tail roster) and the same strict JSON output
schema. ``vanilla_llm`` gets no sleep-physiology guidance and no tool
feedback; the legacy opt-in ``llm_closed_loop`` arm additionally receives
per-round Layer 1/2 evaluation diagnostics (gate verdicts, per-block
diagnostics, comparison deltas) produced by the harness tools.
"""
import json

from .fixtures import Scenario

OUTPUT_SCHEMA_INSTRUCTION = (
    'Respond with EXACTLY one JSON object and nothing else, matching this schema:\n'
    '{"sleep_blocks": [{"id": "<unique string>", "start_utc": "<ISO-8601 UTC instant, e.g. '
    '2026-11-12T15:00:00Z>", "end_utc": "<ISO-8601 UTC instant>", "role": "main" | "nap"}]}\n'
    'Rules:\n'
    '- Every block must satisfy start_utc < end_utc.\n'
    '- Every block must lie inside the planning window [reference_time_utc, horizon_end_utc].\n'
    '- Blocks must not overlap each other.\n'
    '- Use the "main" role for overnight/main sleep and "nap" for short strategic naps.\n'
    '- An empty list is allowed (a plan with no sleep) if you judge it best.'
)

VANILLA_SYSTEM_PROMPT = (
    'You are a sleep scheduler for an airline crew member. You receive one frozen '
    'schedule snapshot and must output one sleep plan as a single strict JSON object. '
    'Do not use any tools. Do not explain. Output JSON only.'
)


def planner_view(scenario: Scenario) -> dict:
    """The frozen planner-visible snapshot: no tail roster, no future leakage."""
    fixture = scenario.fixture
    return {
        'scenario_id': fixture['scenario_id'],
        'reference_time_utc': fixture['reference_time_utc'],
        'horizon_hours': fixture['horizon_hours'],
        'horizon_end_utc': fixture['tail_window']['start_utc'],
        'profile': fixture['profile'],
        'history': fixture['history'],
        'duties': fixture['duties'],
    }


def _user_prompt(scenario: Scenario) -> str:
    view = json.dumps(planner_view(scenario), sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False)
    return (
        'Frozen schedule snapshot for one 5-day (120.0 h) forward-looking planning window:\n'
        f'{view}\n\n'
        'Plan this crew member\'s sleep blocks for the window.\n'
        + OUTPUT_SCHEMA_INSTRUCTION)


def vanilla_messages(scenario: Scenario) -> list[dict]:
    """One-shot prompt: frozen snapshot + schema, no physiology skill, no feedback."""
    return [{'role': 'system', 'content': VANILLA_SYSTEM_PROMPT},
            {'role': 'user', 'content': _user_prompt(scenario)}]


CLOSED_LOOP_SYSTEM_PROMPT = (
    'You are a sleep scheduler for an airline crew member, working in a bounded '
    'closed loop with a physiological evaluation tool. Each round you submit one '
    'sleep plan as a single strict JSON object; the harness then returns the Layer 2 '
    'evaluation of your plan: the strict validity gate verdict with structured '
    'failure reasons, per-block diagnostics (sleep-onset latency, spontaneous sleep '
    'duration, sleep efficiency, cliff margins), the waking-quality score W_eff and '
    'the slow-debt endpoint, and, once a previous candidate exists, its pairwise '
    'deltas. Use the diagnostics to repair or improve your plan each round. Do not '
    'use any tools yourself. Output JSON only.'
)


def closed_loop_messages(scenario: Scenario) -> list[dict]:
    """Round-0 conversation for ``rooster_full``: [system, user(snapshot + schema)].

    The caller keeps this list and appends assistant/feedback turns per round
    (``append_round_feedback``), so every stateless ``provider.complete()``
    call sees the full frozen snapshot, the output schema and all tool
    diagnostics of the previous rounds.
    """
    return [{'role': 'system', 'content': CLOSED_LOOP_SYSTEM_PROMPT},
            {'role': 'user', 'content': _user_prompt(scenario)}]


def append_round_feedback(messages: list[dict], *, raw_output: str | None,
                          diagnostics: dict | None) -> list[dict]:
    """Append one closed-loop exchange: assistant reply + structured feedback.

    The frozen snapshot, the JSON schema and every prior diagnostic stay in
    the conversation; the new user turn only adds the evaluation result of the
    submission just made (and, once a previous candidate exists, the actual
    ``compare_sleep_plans`` metrics). ``diagnostics`` is ``None`` only when the
    submission was not parseable plan JSON at all.
    """
    messages.append({'role': 'assistant', 'content': raw_output if raw_output is not None else ''})
    if diagnostics is None:
        note = ('Your previous response was not a valid plan JSON. Submit one plan for the '
                'same frozen window, matching the JSON schema from the first message.')
    else:
        note = ('Evaluation of your previous submission:\n'
                + json.dumps(diagnostics, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False)
                + '\n\nSubmit an improved plan for the same frozen window. Respond with '
                  'the same JSON schema from the first message.')
    messages.append({'role': 'user', 'content': note})
    return messages
