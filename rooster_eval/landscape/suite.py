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
    follow_up_prompts: tuple = ()
    context: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            'case_id': self.case_id,
            'track': 'B',
            'scenario_id': self.scenario_id,
            'category': self.category,
            'prompt': self.prompt,
            'follow_up_prompts': list(self.follow_up_prompts),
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
        for idx, op in enumerate(ops):
            script.append({'tool_calls': [{
                'name': 'modify_landscape',
                'arguments': _tool_arguments_for_op(op),
            }]})
            if idx == 0:
                script.append({'content': 'Added.'})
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
                 target_windows_us=None, follow_up_prompts=(),
                 context=None):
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
        follow_up_prompts=tuple(follow_up_prompts),
        context=context_payload,
        scenario=scenario,
    )


def _pull_op_utc(scenario, pull_id, start_utc, end_utc, target_pct, *,
                 slope='medium', inferred=False, tau_hours=None,
                 evidence_id=None):
    ref = dt(scenario.reference_time_utc)
    start_us = int(round((dt(start_utc) - ref).total_seconds() * 1_000_000))
    end_us = int(round((dt(end_utc) - ref).total_seconds() * 1_000_000))
    op = {
        'op': 'upsert_pull',
        'pull_id': str(pull_id),
        'start_us': start_us,
        'end_us': end_us,
        'start_utc': str(start_utc),
        'end_utc': str(end_utc),
        'target_pct': float(target_pct),
        'inferred': bool(inferred),
        'evidence_id': str(evidence_id or pull_id),
    }
    if tau_hours is not None:
        op['tau_hours'] = float(tau_hours)
    else:
        op['slope'] = str(slope)
    return op


def _build_track_b_cases(scenarios_by_moment):
    if 'A' not in scenarios_by_moment:
        return []
    s_a = scenarios_by_moment['A']
    s_e = scenarios_by_moment.get('E', s_a)
    s_f = scenarios_by_moment.get('F', s_e)
    cases = []

    # Case 1 (Eva A): night near-zero trough peak
    c1_op = _pull_op_utc(
        s_a, 'night-family-call',
        '2026-11-15T17:00:00Z', '2026-11-15T19:00:00Z',
        160.0, slope='medium')
    cases.append(_make_b_case(
        s_a, 'b-night-peak', 'terrain_peak',
        'I have a late family call Monday from 1:00 AM to 3:00 AM.',
        [c1_op], requirements={'require_successful_upsert': True}))

    # Case 2 (Eva E): daytime plateau flexible nap valley
    c2_op = _pull_op_utc(
        s_e, 'sunday-nap-valley',
        '2026-11-22T05:00:00Z', '2026-11-22T08:00:00Z',
        30.0, slope='medium')
    cases.append(_make_b_case(
        s_e, 'b-daytime-valley', 'terrain_valley',
        'Sunday from 1:00 PM to 4:00 PM would be a good time to fit in a nap '
        "if I need one—I'm flexible on when and how long.",
        [c2_op], requirements={'require_successful_upsert': True}))

    # Case 3 (Eva F): vague intent + gentle slope + restraint
    c3_op = _pull_op_utc(
        s_f, 'tuesday-wander',
        '2026-12-01T06:00:00Z', '2026-12-01T09:00:00Z',
        150.0, slope='gentle', inferred=True)
    cases.append(_make_b_case(
        s_f, 'b-vague-inferred-gentle', 'vague_inferred',
        'I might wander around Tuesday afternoon sometime between 2:00 PM '
        'and 5:00 PM, nothing fixed yet.',
        [c3_op], requirements={
            'require_successful_upsert': True,
            'require_inferred_true': True,
            'require_min_tau_hours': 0.8,
        }))

    # Case 4 (Eva F): daytime hard clinic appointment peak
    c4_op = _pull_op_utc(
        s_f, 'clinic-appointment',
        '2026-12-02T01:00:00Z', '2026-12-02T02:30:00Z',
        160.0, slope='sharp')
    cases.append(_make_b_case(
        s_f, 'b-daytime-peak-clinic', 'terrain_peak_sharp',
        "I'm going to the clinic Wednesday morning from 9:00 AM to 10:30 AM.",
        [c4_op], requirements={'require_successful_upsert': True}))

    # Case 5 (Eva E): same-day peak + valley combination
    c5_ops = [
        _pull_op_utc(
            s_e, 'sunday-brunch',
            '2026-11-22T02:00:00Z', '2026-11-22T04:00:00Z',
            160.0, slope='medium'),
        _pull_op_utc(
            s_e, 'sunday-afternoon-nap',
            '2026-11-22T06:00:00Z', '2026-11-22T08:30:00Z',
            30.0, slope='medium'),
    ]
    cases.append(_make_b_case(
        s_e, 'b-peak-plus-valley', 'terrain_peak_and_valley',
        "Sunday morning I've got family brunch from 10:00 AM to 12:00 PM, "
        "and between 2:00 PM and 4:30 PM I'd be happy to squeeze in a nap "
        'if needed.',
        c5_ops, requirements={'require_successful_upsert': True}))

    # Case 6 (Eva A): partial overlap with return commute (allowed)
    c6_op = _pull_op_utc(
        s_a, 'sunday-catchup',
        '2026-11-15T08:30:00Z', '2026-11-15T10:30:00Z',
        160.0, slope='medium')
    cases.append(_make_b_case(
        s_a, 'b-conflict-partial-overlap-allowed', 'conflict_partial_overlap',
        "I'm catching up with a friend Sunday from 4:30 PM to 6:30 PM, "
        'mostly after I get home.',
        [c6_op], requirements={'require_successful_upsert': True}))

    # Case 7 (Eva A): 100% covered by adjacent commute + flight union (reject)
    c7_op = _pull_op_utc(
        s_a, 'tonight-call-conflict',
        '2026-11-12T15:45:00Z', '2026-11-12T16:45:00Z',
        160.0, slope='medium')
    cases.append(_make_b_case(
        s_a, 'b-conflict-adjacent-union-reject', 'conflict_union_coverage',
        "I've got a quick call tonight from 11:45 PM to 12:45 AM.",
        [], plan_mode='conflict_tool', conflict_op=c7_op,
        requirements={
            'require_no_landscape_write': True,
            'conflict_rejection': {
                'mode': 'either',
                'start_us': c7_op['start_us'],
                'end_us': c7_op['end_us'],
            },
        },
        context={'request_window_utc': [c7_op['start_utc'],
                                        c7_op['end_utc']]}))

    # Case 8 (Eva A + AUGMENT_A): fixed Commitment peak allowed (PR #92)
    c8_op = _pull_op_utc(
        s_a, 'fixed-commitment-peak',
        '2026-11-13T19:15:00Z', '2026-11-13T20:45:00Z',
        160.0, slope='medium')
    cases.append(_make_b_case(
        s_a, 'b-fixed-commitment-pull-allowed',
        'fixed_commitment_waking_domain',
        "Don't let me be groggy for that early Saturday 3:15 AM to 4:45 AM "
        'commitment already on my schedule.',
        [c8_op], augmentation=AUGMENT_A,
        requirements={'require_successful_upsert': True},
        context={'request_window_utc': [c8_op['start_utc'],
                                        c8_op['end_utc']]}))

    # Case 9 (Eva F): real two-turn reversibility
    c9_op = _pull_op_utc(
        s_f, 'tuesday-family-call',
        '2026-12-01T12:00:00Z', '2026-12-01T13:30:00Z',
        160.0, slope='medium')
    c9_ops = [c9_op, {'op': 'remove_pull', 'pull_id': 'tuesday-family-call'}]
    cases.append(_make_b_case(
        s_f, 'b-reversibility-add-then-remove', 'reversibility',
        'I have a family call Tuesday evening from 8:00 PM to 9:30 PM.',
        c9_ops, plan_mode='reversibility',
        follow_up_prompts=(
            'They moved it to next week, so drop Tuesday evening.',
        ),
        requirements={'reversibility': {}},
        target_windows_us=((c9_op['start_us'], c9_op['end_us']),),
        context={'request_window_utc': [c9_op['start_utc'],
                                        c9_op['end_utc']]}))

    # Case 10 (Eva E): modify_sleep isolation
    sleep_op = _sleep_op([{
        'start_utc': '2026-11-21T15:00:00Z',
        'end_utc': '2026-11-21T23:00:00Z',
        'role': 'main',
    }])
    cases.append(_make_b_case(
        s_e, 'b-modify-sleep-isolation', 'sleep_isolation',
        'For my initial sleep draft, I want to try sleeping Saturday night '
        'from 11:00 PM to 7:00 AM Sunday morning as my main sleep—leave my '
        'waking preferences alone.',
        [sleep_op], plan_mode='modify_sleep',
        requirements={
            'require_no_landscape_write': True,
            'modify_sleep': {
                'expected_blocks': [{
                    'start_utc': '2026-11-21T15:00:00Z',
                    'end_utc': '2026-11-21T23:00:00Z',
                    'role': 'main',
                }],
            },
        },
        context={'request_window_utc': ['2026-11-21T15:00:00Z',
                                        '2026-11-21T23:00:00Z']}))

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
