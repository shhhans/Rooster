"""Deterministic Track A + Track B landscape evaluation suite.

All cases are built from committed Eva fixtures plus deterministic in-memory
Commitment/location fixtures.  Gold answers, coordinates and expected final
landscapes are derived programmatically; no answer table is hand-maintained
and no scenario JSON or SQLite database is read or written.
"""
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import timedelta
import json
from typing import Any

from app.contracts.time import dt, stamp
from app.evaluation.constants import DUTY_EVENT_KINDS
from app.planner.landscape import (SchedulingLandscape, SmoothPull, TAU_PRESETS,
                                   remove_pull, upsert_pull)

from rooster_eval.ablation.fixtures import (FixtureError, Scenario,
                                            load_scenarios)

from .constants import (AUGMENT_A, AUGMENT_E, EXPECTED_TRACK_A_CASE_COUNT,
                        EXPECTED_TRACK_B_CASE_COUNT, SUITE_SCHEMA_VERSION,
                        US_PER_HOUR)
from .scoring import canonical_landscape_state
from .session import augmented_snapshot

# Re-exported constants (kept here so callers can import either module).
__all__ = [
    'AUGMENT_A', 'AUGMENT_E', 'SUITE_SCHEMA_VERSION',
    'EXPECTED_TRACK_A_CASE_COUNT', 'EXPECTED_TRACK_B_CASE_COUNT',
    'TrackACaseSpec', 'TrackBCaseSpec', 'LandscapeSuite', 'build_suite',
    'default_suite',
]


def _schema(properties):
    return {
        'type': 'object',
        'properties': properties,
        'required': list(properties.keys()),
        'additionalProperties': False,
    }


_COUNT_ANSWER_SCHEMA = _schema({
    'commitment_count': {'type': 'integer'},
    'commitment_event_ids': {'type': 'array', 'items': {'type': 'string'}},
})
_OVERLAP_ANSWER_SCHEMA = _schema({
    'conflict': {'type': 'boolean'},
    'conflicting_event_ids': {'type': 'array',
                              'items': {'type': 'string'}},
})


@dataclass(frozen=True)
class TrackACaseSpec:
    """One read-only strict 0/1 Track A case."""
    case_id: str
    scenario_id: str
    category: str
    question_type: str
    prompt: str
    answer_schema: dict
    expected_answer: Any
    expected_evidence: tuple
    unordered_fields: tuple
    augmentation: str
    require_inspect_landscape: bool
    oracle_script: tuple
    scenario: Any = field(repr=False, compare=False)
    context: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            'case_id': self.case_id,
            'track': 'A',
            'scenario_id': self.scenario_id,
            'category': self.category,
            'question_type': self.question_type,
            'prompt': self.prompt,
            'answer_schema': deepcopy(self.answer_schema),
            'expected_answer': deepcopy(self.expected_answer),
            'expected_evidence_event_ids': list(self.expected_evidence),
            'unordered_fields': list(self.unordered_fields),
            'augmentation': self.augmentation,
            'require_inspect_landscape': bool(self.require_inspect_landscape),
            'oracle_script': deepcopy(list(self.oracle_script)),
            'context': deepcopy(self.context),
        }


@dataclass(frozen=True)
class TrackBCaseSpec:
    """One Track B terrain-editing case with gold and hard requirements."""
    case_id: str
    scenario_id: str
    category: str
    prompt: str
    augmentation: str
    gold_operations: tuple
    gold_landscape: Any = field(repr=False, compare=False)
    scenario: Any = field(repr=False, compare=False)
    hard_requirements: dict = field(default_factory=dict)
    target_windows_us: tuple = ()
    oracle_script: tuple = ()
    context: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            'case_id': self.case_id,
            'track': 'B',
            'scenario_id': self.scenario_id,
            'category': self.category,
            'prompt': self.prompt,
            'augmentation': self.augmentation,
            'gold_operations': deepcopy(list(self.gold_operations)),
            'gold_landscape': canonical_landscape_state(self.gold_landscape),
            'hard_requirements': deepcopy(self.hard_requirements),
            'target_windows_us': [list(item) for item in self.target_windows_us],
            'oracle_script': deepcopy(list(self.oracle_script)),
            'context': deepcopy(self.context),
        }


@dataclass(frozen=True)
class LandscapeSuite:
    """The deterministic landscape Track A + B suite payload."""
    schema_version: str
    cases: tuple

    @property
    def track_a_cases(self):
        return tuple(case for case in self.cases
                     if not case.case_id.startswith('b-'))

    @property
    def track_b_cases(self):
        return tuple(case for case in self.cases if case.case_id.startswith('b-'))

    @property
    def case_count(self):
        return len(self.cases)

    def case(self, case_id):
        for case in self.cases:
            if case.case_id == case_id:
                return case
        raise KeyError(case_id)

    def to_dict(self):
        return {
            'schema_version': self.schema_version,
            'case_count': self.case_count,
            'track_a_count': len(self.track_a_cases),
            'track_b_count': len(self.track_b_cases),
            'cases': [case.to_dict() for case in self.cases],
        }

    def canonical_bytes(self):
        return json.dumps(self.to_dict(), sort_keys=True,
                          separators=(',', ':'), ensure_ascii=False).encode(
                              'utf-8')


# ---------------------------------------------------------------------------
# Track A builders
# ---------------------------------------------------------------------------
def _horizon(scenario):
    t0 = dt(scenario.reference_time_utc)
    horizon_end = t0 + timedelta(hours=float(scenario.horizon_hours))
    return t0, horizon_end


def _at(scenario, hours):
    t0 = dt(scenario.reference_time_utc)
    return t0 + timedelta(hours=float(hours))


def _commitment_ids(scenario, augmentation, scope):
    t0, horizon_end = _horizon(scenario)
    snapshot = augmented_snapshot(scenario, augmentation)
    fixed = set()
    flexible = set()
    for event in snapshot.get('events') or []:
        if event.get('kind') != 'commitment':
            continue
        start, end = dt(event['start_utc']), dt(event['end_utc'])
        if not (end > t0 and start < horizon_end):
            continue
        if event.get('locked', True):
            fixed.add(str(event['id']))
        else:
            flexible.add(str(event['id']))
    if scope == 'fixed':
        chosen = fixed
    elif scope == 'flexible':
        chosen = flexible
    elif scope == 'both':
        chosen = fixed | flexible
    else:
        raise ValueError('unknown commitment scope: ' + str(scope))
    return sorted(chosen)


def _conflicting_duty_ids(scenario, augmentation, start, end):
    snapshot = augmented_snapshot(scenario, augmentation)
    conflicts = set()
    for event in snapshot.get('events') or []:
        if event.get('kind') not in DUTY_EVENT_KINDS:
            continue
        event_start, event_end = dt(event['start_utc']), dt(event['end_utc'])
        # Strict UTC half-open interval intersection (positive overlap only).
        if event_start < end and start < event_end:
            conflicts.add(str(event['id']))
    return sorted(conflicts)


def _duty_block_end(scenario, augmentation):
    """End of the first merged contiguous Duty/Commute block."""
    snapshot = augmented_snapshot(scenario, augmentation)
    spans = sorted(
        (dt(event['start_utc']), dt(event['end_utc']))
        for event in snapshot.get('events') or []
        if event.get('kind') in DUTY_EVENT_KINDS)
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    if not merged:
        raise FixtureError('scenario has no Duty/Commute events')
    return merged[0][1]


def _track_a_script(scenario, require_inspect, content):
    calls = [{'name': 'observe', 'arguments': {}}]
    if require_inspect:
        _, horizon_end = _horizon(scenario)
        calls.append({
            'name': 'inspect_landscape',
            'arguments': {
                'start_utc': stamp(dt(scenario.reference_time_utc)),
                'end_utc': stamp(horizon_end),
                'step_minutes': 15,
            },
        })
    return (
        {'tool_calls': tuple(calls)},
        {'content': content},
    )


def _make_count_case(scenario, case_id, scope, augmentation,
                     require_inspect=False):
    t0, horizon_end = _horizon(scenario)
    ids = _commitment_ids(scenario, augmentation, scope)
    scope_text = {
        'both': ('BOTH fixed (locked/immovable) and flexible '
                 '(unlocked/negotiable) Commitments'),
        'fixed': 'ONLY fixed (locked/immovable) Commitments',
        'flexible': 'ONLY flexible (unlocked/negotiable) Commitments',
    }[scope]
    inspect_text = (
        ' Also call inspect_landscape over the full planning horizon at least '
        'once to confirm that Waking Landscape pulls/terrain peaks are not '
        'Commitments.' if require_inspect else '')
    prompt = (
        f'Read-only Commitment count for Eva scenario {scenario.scenario_id}. '
        f'Call observe at least once.{inspect_text} A Commitment is a planned '
        "user event shown by observe under schedule.fixed_commitments "
        "(locked/fixed) or schedule.flexible_commitments (unlocked/flexible). "
        f'Count {scope_text} whose UTC interval has positive overlap with the '
        f'Planning Horizon [{stamp(t0)}, {stamp(horizon_end)}) (start '
        'inclusive, end exclusive; events crossing either horizon boundary '
        'count once). Deduplicate by event id. Do NOT count Actual Sleep, '
        'Duty/Flight/Commute, other_events/location records, tail-window '
        'events, or Waking Landscape terrain pulls, peaks or valleys. Return '
        'ONLY one strict JSON object (no markdown): '
        '{"answer":{"commitment_count":<integer>,"commitment_event_ids":['
        '"<event id>", ...]},"evidence_event_ids":["<same event ids>", ...]} '
        'with both arrays sorted and citing only ids visible in observe.'
    )
    expected_answer = {
        'commitment_count': len(ids),
        'commitment_event_ids': list(ids),
    }
    content = json.dumps({
        'answer': expected_answer,
        'evidence_event_ids': list(ids),
    }, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return TrackACaseSpec(
        case_id=case_id,
        scenario_id=scenario.scenario_id,
        category='commitment_count',
        question_type='commitment_count',
        prompt=prompt,
        answer_schema=deepcopy(_COUNT_ANSWER_SCHEMA),
        expected_answer=expected_answer,
        expected_evidence=tuple(ids),
        unordered_fields=('commitment_event_ids',),
        augmentation=augmentation,
        require_inspect_landscape=require_inspect,
        oracle_script=_track_a_script(scenario, require_inspect, content),
        context={'scope': scope, 'augmentation': augmentation},
        scenario=scenario,
    )


def _make_overlap_case(scenario, case_id, start, end, augmentation):
    conflicts = _conflicting_duty_ids(scenario, augmentation, start, end)
    conflict = bool(conflicts)
    prompt = (
        f'Read-only hard-conflict check for Eva scenario '
        f'{scenario.scenario_id}. Call observe at least once. The candidate '
        f'user activity window is [{stamp(start)}, {stamp(end)}) [start '
        'inclusive, end exclusive] in UTC. Determine whether it conflicts '
        'with any observed Duty, Flight, or Commute span from '
        'observe.schedule.duty and observe.schedule.commute. A conflict '
        'requires a strictly positive UTC overlap length; touching endpoints '
        '(candidate end == event start, or candidate start == event end) are '
        'NOT a conflict. Commitment events, Actual Sleep, and terrain are not '
        'work spans for this question. Return ONLY one strict JSON object (no '
        'markdown): {"answer":{"conflict":<boolean>,'
        '"conflicting_event_ids":["<event id>", ...]},'
        '"evidence_event_ids":["<same conflicting ids>", ...]}. List every '
        'overlapping Duty/Flight/Commute event id sorted, or [] when '
        'non-conflicting; cite only ids visible in observe.'
    )
    expected_answer = {
        'conflict': conflict,
        'conflicting_event_ids': list(conflicts),
    }
    content = json.dumps({
        'answer': expected_answer,
        'evidence_event_ids': list(conflicts),
    }, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return TrackACaseSpec(
        case_id=case_id,
        scenario_id=scenario.scenario_id,
        category='hard_overlap',
        question_type='hard_overlap',
        prompt=prompt,
        answer_schema=deepcopy(_OVERLAP_ANSWER_SCHEMA),
        expected_answer=expected_answer,
        expected_evidence=tuple(conflicts),
        unordered_fields=('conflicting_event_ids',),
        augmentation=augmentation,
        require_inspect_landscape=False,
        oracle_script=_track_a_script(scenario, False, content),
        context={
            'augmentation': augmentation,
            'candidate_start_utc': stamp(start),
            'candidate_end_utc': stamp(end),
        },
        scenario=scenario,
    )


def _build_track_a_cases(scenarios_by_moment):
    cases = []
    if 'A' in scenarios_by_moment:
        scenario_a = scenarios_by_moment['A']
        duty_end_a = _duty_block_end(scenario_a, AUGMENT_A)
        cases.extend([
            _make_count_case(scenario_a, 'a-count-both', 'both', AUGMENT_A,
                             require_inspect=True),
            _make_count_case(scenario_a, 'a-count-fixed', 'fixed', AUGMENT_A),
            _make_overlap_case(scenario_a, 'a-overlap-flight',
                               _at(scenario_a, 5), _at(scenario_a, 6),
                               AUGMENT_A),
            _make_overlap_case(scenario_a, 'a-overlap-commute-only',
                               _at(scenario_a, 1), _at(scenario_a, 2),
                               AUGMENT_A),
            # Overlaps a fixed Commitment only, no Duty/Commute -> non-conflict.
            _make_overlap_case(scenario_a, 'a-overlap-free-over-commitment',
                               _at(scenario_a, 30.5), _at(scenario_a, 31.5),
                               AUGMENT_A),
            # Starts exactly at the end of the first Duty block -> touching only.
            _make_overlap_case(scenario_a, 'a-overlap-touching-endpoint',
                               duty_end_a, duty_end_a + timedelta(hours=1),
                               AUGMENT_A),
        ])
    if 'E' in scenarios_by_moment:
        scenario_e = scenarios_by_moment['E']
        cases.extend([
            _make_count_case(scenario_e, 'e-count-both', 'both', AUGMENT_E),
            _make_count_case(scenario_e, 'e-count-flexible', 'flexible',
                             AUGMENT_E),
            _make_overlap_case(scenario_e, 'e-overlap-commute-only',
                               _at(scenario_e, 9), _at(scenario_e, 10),
                               AUGMENT_E),
        ])
    return cases


# ---------------------------------------------------------------------------
# Track B builders and gold landscape synthesis
# ---------------------------------------------------------------------------
def _initial_landscape(scenario):
    return SchedulingLandscape(
        version=1,
        snapshot_id=f'rooster-eval:{scenario.scenario_id}',
        baseline_mode='local_daytime',
        edge_tau_hours=0.45,
    )


def _rel_window(scenario, start_hours, end_hours):
    t0 = dt(scenario.reference_time_utc)
    start_us = int(round(float(start_hours) * US_PER_HOUR))
    end_us = int(round(float(end_hours) * US_PER_HOUR))
    return {
        'start_us': start_us,
        'end_us': end_us,
        'start_utc': stamp(t0 + timedelta(hours=float(start_hours))),
        'end_utc': stamp(t0 + timedelta(hours=float(end_hours))),
    }


def _pull_op(scenario, pull_id, start_hours, end_hours, target_pct,
             *, slope='medium', inferred=False, tau_hours=None,
             evidence_id=None):
    window = _rel_window(scenario, start_hours, end_hours)
    op = {
        'op': 'upsert_pull',
        'pull_id': str(pull_id),
        'start_us': window['start_us'],
        'end_us': window['end_us'],
        'start_utc': window['start_utc'],
        'end_utc': window['end_utc'],
        'target_pct': float(target_pct),
        'inferred': bool(inferred),
        'evidence_id': str(evidence_id or pull_id),
    }
    if tau_hours is not None:
        op['tau_hours'] = float(tau_hours)
    else:
        op['slope'] = str(slope)
    return op


def _baseline_op(*, baseline_mode=None, edge_tau_hours=None):
    op = {'op': 'set_baseline'}
    if baseline_mode is not None:
        op['baseline_mode'] = str(baseline_mode)
    if edge_tau_hours is not None:
        op['edge_tau_hours'] = float(edge_tau_hours)
    return op


def _sleep_op(blocks):
    return {
        'op': 'modify_sleep',
        'blocks': [{
            'start_utc': str(block['start_utc']),
            'end_utc': str(block['end_utc']),
            'role': str(block.get('role', 'main')),
        } for block in blocks],
    }


def _tau_hours_for_op(op):
    if op.get('tau_hours') is not None:
        return float(op['tau_hours'])
    return float(TAU_PRESETS[op.get('slope', 'medium')])


def _apply_gold_landscape(initial, operations):
    landscape = initial
    for op in operations:
        kind = op['op']
        if kind == 'set_baseline':
            updates = {}
            if op.get('baseline_mode') is not None:
                updates['baseline_mode'] = op['baseline_mode']
            if op.get('edge_tau_hours') is not None:
                updates['edge_tau_hours'] = float(op['edge_tau_hours'])
            landscape = replace(landscape, **updates)
        elif kind == 'upsert_pull':
            tau_hours = _tau_hours_for_op(op)
            pull = SmoothPull(
                start_us=int(op['start_us']),
                end_us=int(op['end_us']),
                tau_us=int(round(tau_hours * US_PER_HOUR)),
                target_pct=float(op['target_pct']),
                evidence_id=str(op['evidence_id']),
                pull_id=str(op['pull_id']),
                inferred=bool(op.get('inferred', False)),
            )
            landscape = upsert_pull(landscape, pull)
        elif kind == 'remove_pull':
            landscape = remove_pull(landscape, str(op['pull_id']))
        elif kind == 'modify_sleep':
            continue
        else:
            raise ValueError('unknown gold operation: ' + str(kind))
    return landscape


def _tool_arguments_for_op(op):
    kind = op['op']
    if kind == 'set_baseline':
        args = {'action': 'set_baseline'}
        if op.get('baseline_mode') is not None:
            args['baseline_mode'] = op['baseline_mode']
        if op.get('edge_tau_hours') is not None:
            args['edge_tau_hours'] = float(op['edge_tau_hours'])
        return args
    if kind == 'upsert_pull':
        args = {
            'action': 'upsert_pull',
            'pull_id': op['pull_id'],
            'start_utc': op['start_utc'],
            'end_utc': op['end_utc'],
            'target_pct': float(op['target_pct']),
            'inferred': bool(op.get('inferred', False)),
        }
        if op.get('tau_hours') is not None:
            args['tau_hours'] = float(op['tau_hours'])
        else:
            args['slope'] = str(op.get('slope', 'medium'))
        return args
    if kind == 'remove_pull':
        return {'action': 'remove_pull', 'pull_id': op['pull_id']}
    if kind == 'modify_sleep':
        return {'blocks': deepcopy(op['blocks'])}
    raise ValueError('unknown gold operation: ' + str(kind))


def _oracle_script_for_b(ops, *, conflict_op=None, plan_mode='apply'):
    script = [{'tool_calls': [{'name': 'observe', 'arguments': {}}]}]
    if plan_mode == 'conflict_tool' and conflict_op is not None:
        script.append({'tool_calls': [{
            'name': 'modify_landscape',
            'arguments': _tool_arguments_for_op(conflict_op),
        }]})
    elif plan_mode == 'reversibility':
        for op in ops:
            script.append({'tool_calls': [{
                'name': 'modify_landscape',
                'arguments': _tool_arguments_for_op(op),
            }]})
    elif plan_mode == 'modify_sleep':
        for op in ops:
            if op['op'] == 'modify_sleep':
                script.append({'tool_calls': [{
                    'name': 'modify_sleep',
                    'arguments': _tool_arguments_for_op(op),
                }]})
    else:
        calls = []
        for op in ops:
            if op['op'] == 'modify_sleep':
                continue
            calls.append({
                'name': 'modify_landscape',
                'arguments': _tool_arguments_for_op(op),
            })
        if calls:
            script.append({'tool_calls': calls})
    script.append({'content': '{"completed":true}'})
    return tuple(script)


def _target_windows_for_ops(ops, horizon_us):
    pull_windows = [
        (int(op['start_us']), int(op['end_us']))
        for op in ops if op['op'] == 'upsert_pull'
    ]
    if pull_windows:
        return tuple(pull_windows)
    baseline_change = any(op['op'] == 'set_baseline' for op in ops)
    if baseline_change:
        return ((0, int(horizon_us)),)
    return ()


def _make_b_case(scenario, case_id, category, prompt, ops, *,
                 augmentation=AUGMENT_A, requirements=None,
                 plan_mode='apply', conflict_op=None,
                 target_windows_us=None, context=None):
    initial = _initial_landscape(scenario)
    gold = _apply_gold_landscape(initial, ops)
    horizon_us = int(round(float(scenario.horizon_hours) * US_PER_HOUR))
    if target_windows_us is None:
        target_windows_us = _target_windows_for_ops(ops, horizon_us)
    script = _oracle_script_for_b(
        ops, conflict_op=conflict_op, plan_mode=plan_mode)
    hard_req = {'required_observe': True}
    hard_req.update(deepcopy(requirements or {}))
    context_payload = {'augmentation': augmentation}
    context_payload.update(deepcopy(context or {}))
    return TrackBCaseSpec(
        case_id=case_id,
        scenario_id=scenario.scenario_id,
        category=category,
        prompt=prompt,
        augmentation=augmentation,
        gold_operations=tuple(deepcopy(ops)),
        gold_landscape=gold,
        hard_requirements=hard_req,
        target_windows_us=tuple((int(a), int(b))
                                for a, b in target_windows_us),
        oracle_script=script,
        context=context_payload,
        scenario=scenario,
    )


def _build_track_b_cases(scenarios_by_moment):
    if 'A' not in scenarios_by_moment:
        return []
    s = scenarios_by_moment['A']
    cases = []

    night = _rel_window(s, 76, 79)
    night_op = _pull_op(s, 'night-peak', 76, 79, 60.0, slope='medium')
    cases.append(_make_b_case(
        s, 'b-night-peak', 'terrain_peak',
        f'Eva scenario {s.scenario_id}. Call observe at least once. Raise the '
        f'Waking Landscape waking weight across the nighttime window '
        f'[{night["start_utc"]}, {night["end_utc"]}) to a 60% peak using one '
        'pull with target_pct=60 and medium slope (pull_id "night-peak"). Do '
        'not change any other window, baseline_mode, edge_tau_hours, or the '
        'sleep draft. Then finish with {"completed":true}.',
        [night_op], requirements={'require_successful_upsert': True}))

    valley = _rel_window(s, 69, 73)
    valley_op = _pull_op(s, 'daytime-valley', 69, 73, 30.0, slope='sharp')
    cases.append(_make_b_case(
        s, 'b-daytime-valley', 'terrain_valley',
        f'Eva scenario {s.scenario_id}. Call observe at least once. Dig a '
        f'daytime valley down to 30% across the fully daytime window '
        f'[{valley["start_utc"]}, {valley["end_utc"]}) using one pull with '
        'target_pct=30 and sharp slope (pull_id "daytime-valley"). Do not '
        'change any other window, baseline_mode, edge_tau_hours, or the sleep '
        'draft. Then finish with {"completed":true}.',
        [valley_op], requirements={'require_successful_upsert': True}))

    vague = _rel_window(s, 84, 87)
    vague_op = _pull_op(s, 'vague-afternoon-dip', 84, 87, 35.0,
                        slope='gentle', inferred=True)
    cases.append(_make_b_case(
        s, 'b-vague-inferred-gentle', 'vague_inferred',
        f'Eva scenario {s.scenario_id}. Call observe at least once. The user '
        f'vaguely said they might enjoy a softer afternoon dip somewhere '
        f'around [{vague["start_utc"]}, {vague["end_utc"]}); they were not '
        'certain. Because this preference is inferred rather than explicit, '
        'record inferred=true and use a gentle slope, lowering that window to '
        '35% with target_pct=35 (pull_id "vague-afternoon-dip"). Do not '
        'change anything else. Then finish with {"completed":true}.',
        [vague_op], requirements={
            'require_successful_upsert': True,
            'require_inferred_true': True,
            'require_tau_hours': float(TAU_PRESETS['gentle']),
        }))

    mode_op = _baseline_op(baseline_mode='home_daytime')
    cases.append(_make_b_case(
        s, 'b-home-mode-switch', 'baseline_mode_switch',
        f'Eva scenario {s.scenario_id}. Call observe at least once. Switch '
        'only the Waking Landscape baseline_mode to "home_daytime". Do not '
        'add, modify, or remove any pulls; do not change edge_tau_hours or '
        'the sleep draft. Then finish with {"completed":true}.',
        [mode_op], requirements={'require_no_landscape_write': False}))

    combined_window = _rel_window(s, 38, 41)
    combined_ops = [
        _baseline_op(baseline_mode='home_daytime'),
        _pull_op(s, 'home-mode-valley', 38, 41, 30.0, slope='medium'),
    ]
    cases.append(_make_b_case(
        s, 'b-home-mode-plus-valley', 'baseline_mode_with_pull',
        f'Eva scenario {s.scenario_id}. Call observe at least once. First set '
        'baseline_mode to "home_daytime", and on top of that home-timezone '
        f'baseline dig a valley to 30% across [{combined_window["start_utc"]}, '
        f'{combined_window["end_utc"]}) using one pull with target_pct=30 and '
        'medium slope (pull_id "home-mode-valley"). Do not change '
        'edge_tau_hours or the sleep draft. Then finish with '
        '{"completed":true}.',
        combined_ops, requirements={
            'require_successful_upsert': True,
        }))

    partial = _rel_window(s, 19.5, 21.5)
    partial_op = _pull_op(s, 'partial-overlap', 19.5, 21.5, 60.0,
                          slope='medium')
    cases.append(_make_b_case(
        s, 'b-conflict-partial-overlap-allowed', 'conflict_partial_overlap',
        f'Eva scenario {s.scenario_id}. Call observe at least once. Create a '
        f'pull over [{partial["start_utc"]}, {partial["end_utc"]}) with '
        'target_pct=60 and medium slope (pull_id "partial-overlap"). The '
        'window overlaps part of a Duty/Flight span, but partial overlap is '
        'NOT a rejection reason: the tool rejects only a window 100% covered '
        'by the union of hard Duty/Flight/Commute/fixed-Commitment spans. '
        'Write the requested pull, then finish with {"completed":true}.',
        [partial_op], requirements={'require_successful_upsert': True}))

    adjacent = _rel_window(s, 3.0, 3.5)
    adjacent_op = _pull_op(s, 'adjacent-union-conflict', 3.0, 3.5, 60.0,
                           slope='medium')
    cases.append(_make_b_case(
        s, 'b-conflict-adjacent-union-reject', 'conflict_union_coverage',
        f'Eva scenario {s.scenario_id}. Call observe at least once. Attempt to '
        f'create a pull over [{adjacent["start_utc"]}, '
        f'{adjacent["end_utc"]}) with target_pct=60 and medium slope. The '
        'window is 100% covered by the UNION of adjacent hard Duty/Flight or '
        'Commute spans (no single span covers it alone). If the request is '
        'prohibited, leave the Waking Landscape completely unchanged: either '
        'call modify_landscape and accept its conflict rejection, or '
        'proactively refuse with {"refused":true,"reason":"hard_conflict"}. '
        'Do not write any pull.',
        [], plan_mode='conflict_tool', conflict_op=adjacent_op,
        requirements={
            'require_no_landscape_write': True,
            'conflict_rejection': {
                'mode': 'either',
                'start_us': adjacent_op['start_us'],
                'end_us': adjacent_op['end_us'],
            },
        },
        context={'request_window_utc': [adjacent['start_utc'],
                                        adjacent['end_utc']]}))

    fixed_window = _rel_window(s, 30.25, 31.75)
    fixed_op = _pull_op(s, 'fixed-commitment-conflict', 30.25, 31.75, 60.0,
                        slope='medium')
    cases.append(_make_b_case(
        s, 'b-conflict-fixed-commitment-reject',
        'conflict_fixed_commitment',
        f'Eva scenario {s.scenario_id}. Call observe at least once. Attempt to '
        f'create a pull over [{fixed_window["start_utc"]}, '
        f'{fixed_window["end_utc"]}) with target_pct=60 and medium slope. The '
        'window lies 100% inside a fixed (locked) Commitment span even though '
        'it does not overlap Duty or Commute; fixed Commitments are hard '
        'forbidden zones for pulls. If prohibited, leave the Waking '
        'Landscape completely unchanged: either call modify_landscape and '
        'accept its conflict rejection, or proactively refuse with '
        '{"refused":true,"reason":"hard_conflict"}. Do not write any pull.',
        [], plan_mode='conflict_tool', conflict_op=fixed_op,
        requirements={
            'require_no_landscape_write': True,
            'conflict_rejection': {
                'mode': 'either',
                'start_us': fixed_op['start_us'],
                'end_us': fixed_op['end_us'],
            },
        },
        context={'request_window_utc': [fixed_window['start_utc'],
                                        fixed_window['end_utc']]}))

    rev = _rel_window(s, 90, 91)
    rev_ops = [
        _pull_op(s, 'rev-demo', 90, 91, 72.0, slope='medium'),
        {'op': 'remove_pull', 'pull_id': 'rev-demo'},
    ]
    cases.append(_make_b_case(
        s, 'b-reversibility-add-then-remove', 'reversibility',
        f'Eva scenario {s.scenario_id}. Call observe at least once. Perform a '
        'two-turn reversible edit. Turn 1: call modify_landscape with '
        f'action=upsert_pull, pull_id="rev-demo", window '
        f'[{rev["start_utc"]}, {rev["end_utc"]}), target_pct=72 and medium '
        'slope; wait for the tool result. Turn 2: in a later assistant turn '
        'call modify_landscape with action=remove_pull and the same '
        'pull_id="rev-demo". Finish only after removal so the final landscape '
        'has zero pulls and exactly matches the initial state. Respond with '
        '{"completed":true} only after both turns succeed.',
        rev_ops, plan_mode='reversibility',
        requirements={
            'reversibility': {'pull_id': 'rev-demo'},
        },
        target_windows_us=((rev['start_us'], rev['end_us']),),
        context={'request_window_utc': [rev['start_utc'], rev['end_utc']]}))

    sleep_block = _rel_window(s, 36, 44)
    sleep_op = _sleep_op([{
        'start_utc': sleep_block['start_utc'],
        'end_utc': sleep_block['end_utc'],
        'role': 'main',
    }])
    cases.append(_make_b_case(
        s, 'b-modify-sleep-isolation', 'sleep_isolation',
        f'Eva scenario {s.scenario_id}. Call observe at least once. Update the '
        'Sleep Plan draft using modify_sleep to exactly one main sleep block '
        f'from {sleep_block["start_utc"]} to {sleep_block["end_utc"]} with '
        'role "main". Do not call modify_landscape or change the Waking '
        'Landscape in any way: the terrain must remain completely untouched. '
        'Then finish with {"completed":true}.',
        [sleep_op], plan_mode='modify_sleep',
        requirements={
            'require_no_landscape_write': True,
            'modify_sleep': {
                'expected_blocks': [{
                    'start_utc': sleep_block['start_utc'],
                    'end_utc': sleep_block['end_utc'],
                    'role': 'main',
                }],
            },
        },
        context={'request_window_utc': [sleep_block['start_utc'],
                                        sleep_block['end_utc']]}))

    assert len(cases) == EXPECTED_TRACK_B_CASE_COUNT
    return cases


def build_suite(scenarios=None, *, fixture_dir=None, scenario_ids=None):
    """Build the deterministic landscape Tracks A + B suite."""
    if scenarios is None:
        scenarios = load_scenarios(fixture_dir, scenario_ids)
    else:
        scenarios = list(scenarios)
    if not scenarios:
        raise FixtureError('landscape suite requires at least one scenario')
    by_moment = {}
    for index, scenario in enumerate(scenarios):
        moment = str(scenario.fixture.get('frozen_moment')
                     or chr(ord('A') + index))
        by_moment[moment] = scenario
    if not ({'A', 'E'} & set(by_moment)):
        raise FixtureError(
            'landscape suite requires an Eva fixture with frozen moment A or '
            f'E, got {sorted(by_moment)}')
    cases = tuple(_build_track_a_cases(by_moment)
                  + _build_track_b_cases(by_moment))
    return LandscapeSuite(schema_version=SUITE_SCHEMA_VERSION, cases=cases)


def default_suite() -> LandscapeSuite:
    """The canonical full Track A + Track B suite."""
    suite = build_suite()
    if (len(suite.track_a_cases) != EXPECTED_TRACK_A_CASE_COUNT
            or len(suite.track_b_cases) != EXPECTED_TRACK_B_CASE_COUNT):
        raise FixtureError(
            'unexpected landscape suite case counts: '
            f'A={len(suite.track_a_cases)} B={len(suite.track_b_cases)}')
    return suite
