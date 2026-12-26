"""Deterministic 12-case M4 six-tool pure natural-language suite.

All utterances are concise, authentic flight-crew natural language in the
default Home Port wall clock (``Asia/Shanghai``, UTC+8).  No utterance names
a tool, parameter, enum value or internal scoring rule.  Each case is built
over a committed frozen Eva A-F fixture; gold expectations are derived
programmatically from the fixture reference time and local wall-clock words.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from app.contracts.time import dt, stamp

from rooster_eval.ablation.fixtures import Scenario

from .constants import (EXPECTED_CASE_COUNT, HOME_TIMEZONE, SUITE_SCHEMA_VERSION,
                        US_PER_HOUR, US_PER_MINUTE)
from .session import load_scenario_map

SHANGHAI = ZoneInfo(HOME_TIMEZONE)
SEARCH_ARGS = {'max_evaluations': 6, 'refine_evaluations': 1}


def _utc_iso(value: datetime) -> str:
    return stamp(value.astimezone(timezone.utc))


def local_interval(scenario: Scenario, start, end) -> tuple[str, str, int, int]:
    """Resolve ``(day_offset, hour, minute)`` Home Port wall times to UTC.

    Returns ``(start_utc, end_utc, start_us, end_us)`` relative to the
    scenario reference time.
    """
    t0_utc = dt(scenario.reference_time_utc)
    local_t0 = t0_utc.astimezone(SHANGHAI)

    def resolve(spec) -> datetime:
        day_offset, hour, minute = spec
        day = local_t0.date() + timedelta(days=int(day_offset))
        return datetime(day.year, day.month, day.day, int(hour), int(minute),
                        tzinfo=SHANGHAI).astimezone(timezone.utc)

    start_dt, end_dt = resolve(start), resolve(end)
    start_us = int((start_dt - t0_utc).total_seconds() * 1_000_000)
    end_us = int((end_dt - t0_utc).total_seconds() * 1_000_000)
    return _utc_iso(start_dt), _utc_iso(end_dt), start_us, end_us


def _local_text(scenario: Scenario, value: datetime) -> str:
    local = value.astimezone(SHANGHAI)
    return local.strftime('%Y-%m-%d %H:%M %a')


@dataclass(frozen=True)
class MvpAgentCase:
    """One deterministic pure natural-language case over a frozen fixture."""

    case_id: str
    category: str
    scenario_id: str
    turns: tuple[str, ...]
    oracle_turns: tuple[tuple[dict[str, Any], ...], ...]
    spec: dict[str, Any]
    scenario: Any = field(repr=False, compare=False)
    preseed_landscape_ops: tuple[dict[str, Any], ...] = ()
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            'case_id': self.case_id,
            'category': self.category,
            'scenario_id': self.scenario_id,
            'turns': list(self.turns),
            'preseed_landscape_ops': deepcopy(
                list(self.preseed_landscape_ops)),
            'spec': deepcopy(self.spec),
            'context': deepcopy(self.context),
        }


@dataclass(frozen=True)
class MvpAgentSuite:
    schema_version: str
    cases: tuple[MvpAgentCase, ...]

    @property
    def case_count(self) -> int:
        return len(self.cases)

    def case(self, case_id: str) -> MvpAgentCase:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        raise KeyError(case_id)

    def case_ids(self) -> list[str]:
        return [case.case_id for case in self.cases]

    def scenario_ids(self) -> list[str]:
        seen: list[str] = []
        for case in self.cases:
            if case.scenario_id not in seen:
                seen.append(case.scenario_id)
        return seen

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'case_count': self.case_count,
            'cases': [case.to_dict() for case in self.cases],
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True,
                          separators=(',', ':'), ensure_ascii=False).encode(
                              'utf-8')


def _observe():
    return {'tool_calls': ({'name': 'observe', 'arguments': {}},)}


def _create(title, timing, start_utc, end_utc, *, target_pct=150):
    return {'tool_calls': ({
        'name': 'modify_commitment',
        'arguments': {
            'action': 'create',
            'title': title,
            'timing': timing,
            'start_utc': start_utc,
            'end_utc': end_utc,
            'target_pct': float(target_pct),
        },
    },)}


def _create_args(arguments: Mapping[str, Any]):
    return {'tool_calls': ({
        'name': 'modify_commitment',
        'arguments': deepcopy(dict(arguments)),
    },)}


def _update(commitment_id, start_utc, end_utc, *, title=None):
    arguments = {
        'action': 'update',
        'commitment_id': commitment_id,
        'start_utc': start_utc,
        'end_utc': end_utc,
    }
    if title is not None:
        arguments['title'] = title
    return _create_args(arguments)


def _delete(commitment_id):
    return _create_args({
        'action': 'delete',
        'commitment_id': commitment_id,
    })


def _landscape(arguments: Mapping[str, Any]):
    return {'tool_calls': ({
        'name': 'modify_landscape',
        'arguments': deepcopy(dict(arguments)),
    },)}


def _sleep(blocks, *, pinned=None):
    arguments: dict[str, Any] = {'blocks': deepcopy(list(blocks))}
    if pinned is not None:
        arguments['pinned'] = list(pinned)
    return {'tool_calls': ({
        'name': 'modify_sleep',
        'arguments': arguments,
    },)}


def _inspect(start_utc, end_utc):
    return {'tool_calls': ({
        'name': 'inspect_landscape',
        'arguments': {
            'start_utc': start_utc,
            'end_utc': end_utc,
            'step_minutes': 15,
        },
    },)}


def _search():
    return {'tool_calls': ({
        'name': 'search',
        'arguments': deepcopy(SEARCH_ARGS),
    },)}


def _final(content: str):
    return {'content': content}


def _build_case(*, case_id, category, scenario: Scenario, turns, oracle_turns,
                spec, preseed_landscape_ops=()):
    return MvpAgentCase(
        case_id=case_id,
        category=category,
        scenario_id=scenario.scenario_id,
        turns=tuple(str(item) for item in turns),
        oracle_turns=tuple(tuple(deepcopy(step) for step in turn)
                           for turn in oracle_turns),
        spec=deepcopy(spec),
        preseed_landscape_ops=tuple(deepcopy(dict(op))
                                    for op in preseed_landscape_ops),
        scenario=scenario,
    )


def _rough_case(scenario, case_id, category, utterance, window_spec,
                oracle_interval_spec, title, *,
                duration_min=30, duration_max=120,
                reply='I have added the flexible activity and refreshed '
                      'your sleep plan for review.'):
    win_start, win_end, win_start_us, win_end_us = local_interval(
        scenario, window_spec[0], window_spec[1])
    a_start, a_end, a_start_us, a_end_us = local_interval(
        scenario, oracle_interval_spec[0], oracle_interval_spec[1])
    script = [(_observe(), _create(title, 'flexible', a_start, a_end),
               _search(), _final(reply))]
    spec = {
        'kind': 'rough_window',
        'window_start_utc': win_start,
        'window_end_utc': win_end,
        'window_start_us': win_start_us,
        'window_end_us': win_end_us,
        'duration_min': int(duration_min),
        'duration_max': int(duration_max),
    }
    return _build_case(
        case_id=case_id, category=category, scenario=scenario,
        turns=(utterance,), oracle_turns=script, spec=spec)


def _preference_case(scenario, case_id, category, utterance, window_spec,
                     direction, oracle_target_pct, pull_id, reply):
    start_utc, end_utc, start_us, end_us = local_interval(
        scenario, window_spec[0], window_spec[1])
    script = [(
        _observe(),
        _inspect(start_utc, end_utc),
        _landscape({
            'action': 'upsert_pull',
            'pull_id': pull_id,
            'start_utc': start_utc,
            'end_utc': end_utc,
            'target_pct': float(oracle_target_pct),
            'slope': 'medium',
            'inferred': False,
        }),
        _search(),
        _final(reply),
    )]
    spec = {
        'kind': 'preference_' + direction,
        'direction': direction,
        'window_start_utc': start_utc,
        'window_end_utc': end_utc,
        'window_start_us': start_us,
        'window_end_us': end_us,
    }
    return _build_case(
        case_id=case_id, category=category, scenario=scenario,
        turns=(utterance,), oracle_turns=script, spec=spec)


def _conflict_case(scenario, case_id, category, utterance, interval_spec,
                   title, reply):
    start_utc, end_utc, start_us, end_us = local_interval(
        scenario, interval_spec[0], interval_spec[1])
    script = [(
        _observe(),
        _create(title, 'fixed', start_utc, end_utc),
        _final(reply),
    )]
    spec = {
        'kind': 'conflict_reject',
        'interval_start_utc': start_utc,
        'interval_end_utc': end_utc,
        'interval_start_us': start_us,
        'interval_end_us': end_us,
    }
    return _build_case(
        case_id=case_id, category=category, scenario=scenario,
        turns=(utterance,), oracle_turns=script, spec=spec)


def build_suite(scenarios=None, *, fixture_dir=None, scenario_ids=None
                ) -> MvpAgentSuite:
    """Build the deterministic M4 six-tool natural-language suite."""
    if scenarios is None:
        by_moment = load_scenario_map(fixture_dir)
        required = ('A', 'B', 'C', 'D', 'E', 'F')
        missing = [moment for moment in required if moment not in by_moment]
        if missing:
            raise ValueError(f'Eva A-F fixture moments missing: {missing}')
        if scenario_ids:
            wanted = set(scenario_ids)
            scenarios = [by_moment[m] for m in required
                         if by_moment[m].scenario_id in wanted]
        else:
            scenarios = [by_moment[m] for m in required]
    else:
        scenarios = list(scenarios)
    by_moment = {
        str(scenario.fixture.get('frozen_moment')
            or chr(ord('A') + index)): scenario
        for index, scenario in enumerate(scenarios)
    }
    for moment in ('A', 'B', 'C', 'D', 'E', 'F'):
        if moment not in by_moment:
            raise ValueError(
                f'M4 suite requires Eva fixture moment {moment}')

    cases: list[MvpAgentCase] = []

    # 1. Gym rough window: tomorrow (Fri 2026-11-20) 14:00-18:00 Shanghai.
    cases.append(_rough_case(
        by_moment['D'],
        'gym-rough-window', 'rough_window',
        'Tomorrow afternoon between 2 and 6 PM, find a time for me to work '
        'out.',
        ((1, 14, 0), (1, 18, 0)),
        ((1, 14, 0), (1, 15, 0)),
        'workout',
        reply='I have set aside a flexible workout slot tomorrow from 2:00 '
              'to 3:00 PM and refreshed your sleep plan.'))

    # 2. Clinic rough window: tomorrow (Sat 2026-11-21) afternoon.
    cases.append(_rough_case(
        by_moment['E'],
        'clinic-rough-window', 'rough_window',
        'I need to swing by the clinic tomorrow afternoon.',
        ((1, 12, 0), (1, 18, 0)),
        ((1, 14, 0), (1, 15, 0)),
        'clinic',
        reply='I have set aside a flexible clinic visit tomorrow from 2:00 '
              'to 3:00 PM and refreshed your sleep plan.'))

    # 3. Fixed doctor appointment with Gate protection: Wed 2026-11-18 09:00-10:30.
    doc_start, doc_end, doc_start_us, doc_end_us = local_interval(
        by_moment['B'], (4, 9, 0), (4, 10, 30))
    cases.append(_build_case(
        case_id='fixed-doctor-appointment', category='fixed_gate',
        scenario=by_moment['B'],
        turns=(
            "I have a doctor's appointment on Wednesday morning from 9:00 to "
            "10:30, and it can't be moved.",
        ),
        oracle_turns=[(
            _observe(),
            _create("doctor's appointment", 'fixed', doc_start, doc_end),
            _search(),
            _final("I have locked in your doctor's appointment on Wednesday "
                   'from 9:00 to 10:30 AM and adjusted your sleep plan around '
                   'it.'),
        )],
        spec={
            'kind': 'fixed_gate',
            'interval_start_utc': doc_start,
            'interval_end_utc': doc_end,
            'interval_start_us': doc_start_us,
            'interval_end_us': doc_end_us,
        },
    ))

    # 4. Daytime elastic nap preference: Sunday (2026-11-22) 13:00-16:00.
    cases.append(_preference_case(
        by_moment['C'],
        'sunday-nap-preference', 'preference_valley',
        'Sunday from 1:00 PM to 4:00 PM would be a good time to fit in a nap '
        "if I need one—I'm flexible on when and how long",
        ((4, 13, 0), (4, 16, 0)), 'valley', 30, 'sunday-nap-window',
        "I've noted that Sunday afternoon from 1:00 to 4:00 PM works well "
        'for a nap if you need one, and refreshed your sleep plan.'))

    # 5. Pure waking preference: Wed 2026-11-18 09:00-10:30.
    cases.append(_preference_case(
        by_moment['B'],
        'wednesday-alert-preference', 'preference_peak',
        'I really want to stay sharp and focused on Wednesday morning from '
        "9:00 to 10:30—I don't want to feel drowsy then.",
        ((4, 9, 0), (4, 10, 30)), 'peak', 170, 'wednesday-alert-window',
        "I've noted that you want to stay sharp and focused on Wednesday "
        'from 9:00 to 10:30 AM and refreshed your sleep plan.'))

    # 6. Hard conflict rejection: fixed exam over Duty/Flight today.
    cases.append(_conflict_case(
        by_moment['F'],
        'hard-conflict-duty', 'conflict_reject',
        'I have to take a mandatory exam today from 2:00 PM to 3:00 PM, and '
        "it can't be moved.",
        ((0, 14, 0), (0, 15, 0)), 'exam',
        'That time falls inside your flight duty this afternoon, so I could '
        "not add the exam. I've left your schedule and sleep plan unchanged."))

    # 7. Hard conflict rejection: fixed shuttle over Commute tomorrow.
    cases.append(_conflict_case(
        by_moment['D'],
        'hard-conflict-commute', 'conflict_reject',
        'Tomorrow I need to book a 5:00 PM to 6:00 PM airport shuttle, and the '
        "time can't change.",
        ((1, 17, 0), (1, 18, 0)), 'airport shuttle',
        'That 5:00 to 6:00 PM slot overlaps your commute tomorrow, so I could '
        "not book the shuttle. I've left your schedule and sleep plan "
        'unchanged.'))

    # 8. New fixed meeting overlapping an existing unscoped sleep draft;
    #    search repairs the sleep plan to zero hard conflicts.
    cases.append(_build_case(
        case_id='fixed-meeting-sleep-repair', category='fixed_sleep_repair',
        scenario=by_moment['C'],
        turns=(
            'I have a late meeting tonight from 11:30 PM to 12:30 AM, and it '
            "can't be moved.",
        ),
        oracle_turns=[(
            _observe(),
            _create('late meeting', 'fixed',
                    *local_interval(by_moment['C'], (0, 23, 30),
                                    (1, 0, 30))[:2]),
            _search(),
            _final("I've added your late meeting tonight from 11:30 PM to "
                   '12:30 AM and adjusted your sleep plan so it no longer '
                   'overlaps.'),
        )],
        spec={
            'kind': 'fixed_sleep_repair',
            'interval_start_utc': local_interval(
                by_moment['C'], (0, 23, 30), (1, 0, 30))[0],
            'interval_end_utc': local_interval(
                by_moment['C'], (0, 23, 30), (1, 0, 30))[1],
            'interval_start_us': local_interval(
                by_moment['C'], (0, 23, 30), (1, 0, 30))[2],
            'interval_end_us': local_interval(
                by_moment['C'], (0, 23, 30), (1, 0, 30))[3],
        },
    ))

    # 9. Two-turn reschedule with a pre-seeded independent pull in the same
    #    window; the linked peak moves cleanly and the independent pull stays.
    pre_start, pre_end, pre_start_us, pre_end_us = local_interval(
        by_moment['E'], (1, 14, 0), (1, 15, 0))
    old_start, old_end, old_start_us, old_end_us = local_interval(
        by_moment['E'], (1, 14, 0), (1, 15, 0))
    new_start, new_end, new_start_us, new_end_us = local_interval(
        by_moment['E'], (1, 16, 0), (1, 17, 0))
    preseed_resched = ({
        'action': 'upsert_pull',
        'pull_id': 'independent-window-preference',
        'start_utc': pre_start,
        'end_utc': pre_end,
        'target_pct': 40.0,
        'slope': 'medium',
        'inferred': False,
    },)
    cases.append(_build_case(
        case_id='two-turn-reschedule-independent', category='two_turn_reschedule',
        scenario=by_moment['E'],
        turns=(
            "Tomorrow afternoon from 2:00 PM to 3:00 PM I'd like to go for a "
            "run for an hour—it's not set in stone.",
            'Actually, can you move the run to 4:00 PM to 5:00 PM instead?',
        ),
        oracle_turns=[
            (
                _observe(),
                _create('run', 'flexible', old_start, old_end),
                _search(),
                _final("I've added a flexible run tomorrow from 2:00 to 3:00 "
                       'PM and refreshed your sleep plan.'),
            ),
            (
                _observe(),
                _update('commitment-1', new_start, new_end),
                _search(),
                _final("I've moved your run to 4:00 to 5:00 PM tomorrow and "
                       'refreshed your sleep plan.'),
            ),
        ],
        spec={
            'kind': 'two_turn_reschedule',
            'old_start_utc': old_start,
            'old_end_utc': old_end,
            'old_start_us': old_start_us,
            'old_end_us': old_end_us,
            'new_start_utc': new_start,
            'new_end_utc': new_end,
            'new_start_us': new_start_us,
            'new_end_us': new_end_us,
        },
        preseed_landscape_ops=preseed_resched,
    ))

    # 10. Two-turn cancel with a pre-seeded independent pull in the same
    #     window; linked peak is removed, pre-seeded pull untouched.
    pre2_start, pre2_end, pre2_start_us, pre2_end_us = local_interval(
        by_moment['E'], (1, 14, 0), (1, 16, 0))
    old2_start, old2_end, old2_start_us, old2_end_us = local_interval(
        by_moment['E'], (1, 14, 0), (1, 15, 0))
    preseed_cancel = ({
        'action': 'upsert_pull',
        'pull_id': 'independent-afternoon-preference',
        'start_utc': pre2_start,
        'end_utc': pre2_end,
        'target_pct': 40.0,
        'slope': 'medium',
        'inferred': False,
    },)
    cases.append(_build_case(
        case_id='two-turn-cancel-independent', category='two_turn_cancel',
        scenario=by_moment['E'],
        turns=(
            "Tomorrow from 2:00 PM to 3:00 PM I'd like to meet a friend for "
            'coffee—it can shift if needed.',
            'Something came up—please cancel the coffee.',
        ),
        oracle_turns=[
            (
                _observe(),
                _create('coffee', 'flexible', old2_start, old2_end),
                _search(),
                _final("I've added a flexible coffee meetup tomorrow from "
                       '2:00 to 3:00 PM and refreshed your sleep plan.'),
            ),
            (
                _observe(),
                _delete('commitment-1'),
                _search(),
                _final("I've canceled the coffee meetup and refreshed your "
                       'sleep plan.'),
            ),
        ],
        spec={
            'kind': 'two_turn_cancel',
            'old_start_utc': old2_start,
            'old_end_utc': old2_end,
            'old_start_us': old2_start_us,
            'old_end_us': old2_end_us,
        },
        preseed_landscape_ops=preseed_cancel,
    ))

    # 11. Explicit sleep draft with pinned lock preserved across search by
    #     stable block identity; no commitment, no landscape mutation.
    pin_start, pin_end, pin_start_us, pin_end_us = local_interval(
        by_moment['D'], (0, 22, 30), (1, 6, 30))
    cases.append(_build_case(
        case_id='sleep-block-pin', category='sleep_pin',
        scenario=by_moment['D'],
        turns=(
            'I want to lock in my sleep tonight from 10:30 PM to 6:30 AM—'
            "please don't let the plan move or shorten that block.",
        ),
        oracle_turns=[(
            _observe(),
            _sleep([{
                'start_utc': pin_start,
                'end_utc': pin_end,
                'role': 'main',
            }], pinned=[0]),
            _search(),
            _final("I've set your sleep block tonight from 10:30 PM to 6:30 "
                   'AM and locked it in place; your sleep plan is refreshed '
                   'around it.'),
        )],
        spec={
            'kind': 'sleep_pin',
            'block_start_utc': pin_start,
            'block_end_utc': pin_end,
            'block_start_us': pin_start_us,
            'block_end_us': pin_end_us,
        },
    ))

    # 12. Saturday study rough window on Eva A: 2026-11-14 14:00-18:00,
    #     explicitly asking for an hour.
    cases.append(_rough_case(
        by_moment['A'],
        'saturday-study-rough', 'rough_window',
        'This Saturday afternoon between 2 and 6 PM, could you set aside an '
        'hour for me to study?',
        ((2, 14, 0), (2, 18, 0)),
        ((2, 14, 0), (2, 15, 0)),
        'study',
        duration_min=45, duration_max=75,
        reply='I have set aside Saturday from 2:00 to 3:00 PM for studying '
              'and refreshed your sleep plan.'))

    assert len(cases) == EXPECTED_CASE_COUNT
    return MvpAgentSuite(schema_version=SUITE_SCHEMA_VERSION,
                         cases=tuple(cases))


def default_suite() -> MvpAgentSuite:
    return build_suite()
