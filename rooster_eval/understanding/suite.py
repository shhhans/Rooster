"""Deterministic 42-question (6 Eva scenarios x T1-T7) understanding v2 suite.

Every gold answer and evidence event-ID set is computed programmatically from
the committed Eva A-F scenario fixtures plus the deterministic ``observe``
payload of the real ``PlannerToolSession``.  No answer table is hand-maintained
and no local SQLite database is read or written.
"""
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
import json
from typing import Any
from zoneinfo import ZoneInfo

from app.contracts.time import dt, stamp

from rooster_eval.ablation.fixtures import (FixtureError, Scenario,
                                            load_scenarios)

from .session import baseline_sleep_plan, create_scenario_session

SUITE_SCHEMA_VERSION = 'rooster-eval-understanding-v2'
QUESTION_TYPES = ('T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7')
QUESTIONS_PER_SCENARIO = 7
EXPECTED_SCENARIO_COUNT = 6
EXPECTED_QUESTION_COUNT = 42
T7_FLOAT_TOLERANCE = 0.01
T7_FLOAT_FIELDS = ('exceedance_hours', 'reserve_score_end')

_US_PER_MINUTE = 60_000_000
_US_PER_HOUR = 3_600_000_000

_MOMENT_CONFIG = {
    'A': {'t4_hours': 24.0, 't5_mode': 'commute_only_conflict',
          't2_selection': 'actual_latest', 't2_boundary': 'start',
          't2_timezone': 'Asia/Kolkata', 't6_track': 'location'},
    'B': {'t4_hours': 36.0, 't5_mode': 'flight_only_conflict',
          't2_selection': 'first_upcoming_flight', 't2_boundary': 'start',
          't2_timezone': 'America/New_York', 't6_track': 'intake'},
    'C': {'t4_hours': 48.0, 't5_mode': 'non_conflict',
          't2_selection': 'first_upcoming_flight', 't2_boundary': 'start',
          't2_timezone': 'Europe/London', 't6_track': 'location'},
    'D': {'t4_hours': 36.0, 't5_mode': 'boundary_conflict',
          't2_selection': 'actual_latest', 't2_boundary': 'start',
          't2_timezone': 'Asia/Tokyo', 't6_track': 'location'},
    'E': {'t4_hours': 36.0, 't5_mode': 'non_conflict',
          't2_selection': 'first_active_flight', 't2_boundary': 'end',
          't2_timezone': 'Pacific/Auckland', 't6_track': 'intake'},
    'F': {'t4_hours': 48.0, 't5_mode': 'non_conflict',
          't2_selection': 'actual_latest', 't2_boundary': 'start',
          't2_timezone': 'America/Los_Angeles', 't6_track': 'location'},
}


def _schema(properties, *, required=None):
    return {
        'type': 'object',
        'properties': properties,
        'required': list(properties.keys()) if required is None else list(required),
        'additionalProperties': False,
    }


def _window_schema():
    return _schema({
        'start_utc': {'type': 'string'},
        'end_utc': {'type': 'string'},
    })


_ANSWER_SCHEMAS = {
    'T1': _schema({
        'episode_count': {'type': 'integer'},
        'total_minutes': {'type': 'integer'},
    }),
    'T2': _schema({
        'event_id': {'type': 'string'},
        'boundary_utc': {'type': 'string'},
        'boundary_local': {'type': 'string'},
        'timezone': {'type': 'string'},
    }),
    'T3': _schema({
        'event_id': {'type': 'string'},
        'starts_in_minutes': {'type': 'integer'},
        'duration_minutes': {'type': 'integer'},
    }),
    'T4': _schema({
        'free_window_count': {'type': 'integer'},
        'total_free_minutes': {'type': 'integer'},
        'free_windows': {'type': 'array', 'items': _window_schema()},
    }),
    'T5': _schema({
        'conflict': {'type': 'boolean'},
        'conflicting_event_ids': {'type': 'array',
                                  'items': {'type': 'string'}},
    }),
    'T6': _schema({
        'track': {'type': 'string', 'enum': ['location', 'intake']},
        'evidence_status': {
            'type': 'string',
            'enum': ['determinate', 'insufficient_evidence'],
        },
        'value': {'type': ['string', 'null']},
    }),
    'T7': _schema({
        'gate_passed': {'type': 'boolean'},
        'exceedance_hours': {'type': 'number'},
        'reserve_score_end': {'type': 'number'},
        'severe_fatigue_period_count': {'type': 'integer'},
        'severe_fatigue_windows': {'type': 'array', 'items': _window_schema()},
    }),
}


@dataclass(frozen=True)
class QuestionSpec:
    """One deterministic question with its strict gold and evidence contract."""
    scenario_id: str
    question_id: str
    question_type: str
    prompt: str
    answer_schema: dict
    expected_answer: Any
    expected_evidence: tuple
    tolerance: float = 0.0
    tolerance_fields: tuple = ()
    unordered_fields: tuple = ()
    context: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            'scenario_id': self.scenario_id,
            'question_id': self.question_id,
            'question_type': self.question_type,
            'prompt': self.prompt,
            'answer_schema': deepcopy(self.answer_schema),
            'expected_answer': deepcopy(self.expected_answer),
            'expected_evidence_event_ids': list(self.expected_evidence),
            'tolerance': float(self.tolerance),
            'tolerance_fields': list(self.tolerance_fields),
            'unordered_fields': list(self.unordered_fields),
            'context': deepcopy(self.context),
        }


@dataclass(frozen=True)
class ScenarioSpec:
    """One Eva scenario batch of exactly T1-T7 questions."""
    scenario_id: str
    frozen_moment: str
    route_family: str
    reference_time_utc: str
    horizon_hours: float
    horizon_end_utc: str
    profile: dict
    baseline_sleep_plan: tuple
    questions: tuple
    scenario: Any = field(repr=False, compare=False)

    def to_dict(self):
        return {
            'scenario_id': self.scenario_id,
            'frozen_moment': self.frozen_moment,
            'route_family': self.route_family,
            'reference_time_utc': self.reference_time_utc,
            'horizon_hours': float(self.horizon_hours),
            'horizon_end_utc': self.horizon_end_utc,
            'profile': deepcopy(self.profile),
            'baseline_sleep_plan': [deepcopy(dict(block))
                                    for block in self.baseline_sleep_plan],
            'questions': [question.to_dict() for question in self.questions],
        }


@dataclass(frozen=True)
class UnderstandingSuite:
    """The deterministic understanding v2 suite payload."""
    schema_version: str
    scenarios: tuple

    @property
    def questions(self):
        return tuple(question for scenario in self.scenarios
                     for question in scenario.questions)

    @property
    def question_count(self):
        return len(self.questions)

    def scenario(self, scenario_id):
        for scenario in self.scenarios:
            if scenario.scenario_id == scenario_id:
                return scenario
        raise KeyError(scenario_id)

    def to_dict(self):
        return {
            'schema_version': self.schema_version,
            'scenario_count': len(self.scenarios),
            'question_count': self.question_count,
            'scenarios': [scenario.to_dict() for scenario in self.scenarios],
        }

    def canonical_bytes(self):
        return json.dumps(self.to_dict(), sort_keys=True, separators=(',', ':'),
                          ensure_ascii=False).encode('utf-8')


def _overlap_dt(start, end, other_start, other_end):
    return start < other_end and other_start < end


def _overlap_us(start_us, end_us, other_start_us, other_end_us):
    return start_us < other_end_us and other_start_us < end_us


def _make_question(scenario_id, question_type, prompt, expected_answer,
                   expected_evidence, *, tolerance=0.0, tolerance_fields=(),
                   unordered_fields=(), context=None):
    return QuestionSpec(
        scenario_id=scenario_id,
        question_id=question_type,
        question_type=question_type,
        prompt=prompt,
        answer_schema=deepcopy(_ANSWER_SCHEMAS[question_type]),
        expected_answer=expected_answer,
        expected_evidence=tuple(expected_evidence),
        tolerance=float(tolerance),
        tolerance_fields=tuple(tolerance_fields),
        unordered_fields=tuple(unordered_fields),
        context=deepcopy(context or {}),
    )


def _question_t1(scenario, observed, t0):
    window_hours = 48
    window_start = t0 - timedelta(hours=window_hours)
    window_end = t0
    included = []
    total_minutes = 0
    for event in observed['schedule'].get('actual_sleep', ()):
        start, end = dt(event['start_utc']), dt(event['end_utc'])
        if _overlap_dt(start, end, window_start, window_end):
            included.append(event)
            clipped = (min(end, window_end) - max(start, window_start))
            total_minutes += int(round(clipped.total_seconds() / 60.0))
    included.sort(key=lambda item: (dt(item['start_utc']), item['id']))
    evidence = sorted(event['id'] for event in included)
    prompt = (
        f'From {stamp(window_start)} to Reference Time ({stamp(window_end)}) '
        '[start inclusive, end exclusive], count the recorded Actual Sleep '
        'episodes overlapping this window and sum the recorded Actual Sleep '
        'minutes inside the window. Use only completed Actual Sleep records '
        'visible at Reference Time; ignore inferred awake spans, Sleep Plan '
        'blocks, and anything after Reference Time. Return episode_count and '
        'total_minutes. Cite every included episode\'s event ID in '
        'evidence_event_ids.'
    )
    answer = {'episode_count': len(included), 'total_minutes': total_minutes}
    context = {'window_start_utc': stamp(window_start),
               'window_end_utc': stamp(window_end),
               'window_hours': window_hours}
    return _make_question(scenario.scenario_id, 'T1', prompt, answer, evidence,
                          context=context)


def _select_t2_event(observed, selection, t0):
    schedule = observed['schedule']
    if selection == 'actual_latest':
        events = list(schedule.get('actual_sleep', ()))
        if not events:
            raise FixtureError('T2 actual_latest requires Actual Sleep history')
        return max(events, key=lambda item: (dt(item['start_utc']), item['id']))
    flights = [item for item in schedule.get('duty', ())
               if item.get('kind') == 'flight']
    if selection == 'first_upcoming_flight':
        flights = [item for item in flights if dt(item['start_utc']) > t0]
    elif selection == 'first_active_flight':
        flights = [item for item in flights if dt(item['end_utc']) > t0]
    else:
        raise ValueError('unknown T2 selection: ' + str(selection))
    if not flights:
        raise FixtureError('T2 selection found no matching flight: ' + selection)
    return min(flights, key=lambda item: (dt(item['start_utc']), item['id']))


_T2_SELECTION_TEXT = {
    'actual_latest': 'the completed Actual Sleep episode with the latest '
                     'recorded start time visible at Reference Time',
    'first_upcoming_flight': 'the earliest scheduled flight whose planned '
                              'departure is after Reference Time',
    'first_active_flight': 'the earliest flight whose scheduled arrival is '
                           'after Reference Time (already in progress at '
                           'Reference Time)',
}


def _question_t2(scenario, observed, t0, config):
    selection = config['t2_selection']
    boundary = config['t2_boundary']
    timezone_name = config['t2_timezone']
    event = _select_t2_event(observed, selection, t0)
    instant = dt(event['start_utc'] if boundary == 'start' else event['end_utc'])
    zone = ZoneInfo(timezone_name)
    local = instant.astimezone(zone).isoformat(timespec='seconds')
    boundary_word = ('scheduled start' if boundary == 'start'
                     else 'scheduled arrival')
    if selection == 'actual_latest':
        boundary_word = 'recorded start' if boundary == 'start' else 'recorded end'
    prompt = (
        f'Convert the {boundary_word} of {_T2_SELECTION_TEXT[selection]} to '
        f'the IANA timezone {timezone_name}. Return event_id, boundary_utc '
        '(exact UTC ISO-8601 string), boundary_local (ISO-8601 local time '
        f'with numeric offset in {timezone_name}), and timezone '
        f'("{timezone_name}"). Cite the event\'s ID in evidence_event_ids.'
    )
    answer = {
        'event_id': event['id'],
        'boundary_utc': stamp(instant),
        'boundary_local': local,
        'timezone': timezone_name,
    }
    context = {'target_timezone': timezone_name, 'selection': selection,
               'boundary': boundary}
    return _make_question(scenario.scenario_id, 'T2', prompt, answer,
                          [event['id']], context=context)


def _question_t3(scenario, observed, t0):
    candidates = [event for event in observed['schedule'].get('duty', ())
                  if event.get('kind') in ('flight', 'duty')
                  and dt(event['end_utc']) > t0]
    if not candidates:
        raise FixtureError('T3 requires an uncompleted Duty/flight event')
    event = min(candidates, key=lambda item: (dt(item['start_utc']), item['id']))
    start, end = dt(event['start_utc']), dt(event['end_utc'])
    starts_in = int(round((start - t0).total_seconds() / 60.0))
    duration = int(round((end - start).total_seconds() / 60.0))
    prompt = (
        'Among all observed Duty/flight events whose scheduled end is after '
        'Reference Time, select the earliest by scheduled start (if it is '
        'already in progress at Reference Time, its starts_in_minutes is '
        'negative). Return event_id, starts_in_minutes (exact signed integer '
        'minutes from Reference Time to scheduled start), and duration_minutes '
        '(scheduled end minus scheduled start in exact integer minutes). Cite '
        'the selected event\'s ID in evidence_event_ids.'
    )
    answer = {'event_id': event['id'], 'starts_in_minutes': starts_in,
              'duration_minutes': duration}
    return _make_question(scenario.scenario_id, 'T3', prompt, answer,
                          [event['id']],
                          context={'selection': 'earliest_not_ended_at_t0'})


def _question_t4(scenario, observed, t0, config):
    hours = float(config['t4_hours'])
    window_start = t0
    window_end = t0 + timedelta(hours=hours)
    clipped = []
    total_minutes = 0
    for window in observed['schedule'].get('free_windows', ()):
        start = max(dt(window['start_utc']), window_start)
        end = min(dt(window['end_utc']), window_end)
        if end > start:
            clipped.append((start, end))
            total_minutes += int(round((end - start).total_seconds() / 60.0))
    clipped.sort(key=lambda item: (item[0], item[1]))
    free_windows = [{'start_utc': stamp(start), 'end_utc': stamp(end)}
                    for start, end in clipped]
    schedule = observed['schedule']
    hard = (list(schedule.get('duty', ()))
            + list(schedule.get('commute', ()))
            + list(schedule.get('fixed_commitments', ())))
    evidence = sorted({
        event['id'] for event in hard
        if _overlap_dt(dt(event['start_utc']), dt(event['end_utc']),
                       window_start, window_end)
    })
    prompt = (
        f'Within the sub-horizon [{stamp(window_start)}, {stamp(window_end)}) '
        '[start inclusive, end exclusive], list every free sleepable window '
        'after subtracting all Duty/flight, Commute and fixed Commitment hard '
        'boundaries. Clip windows to the sub-horizon; omit zero-length '
        'windows. Return free_window_count, total_free_minutes (exact '
        'integer), and free_windows as chronologically sorted '
        '{start_utc, end_utc} objects. Cite in evidence_event_ids every hard '
        'Duty/flight, Commute or fixed Commitment event that overlaps the '
        'sub-horizon.'
    )
    answer = {
        'free_window_count': len(free_windows),
        'total_free_minutes': total_minutes,
        'free_windows': free_windows,
    }
    context = {'window_start_utc': stamp(window_start),
               'window_end_utc': stamp(window_end),
               'sub_horizon_hours': hours}
    return _make_question(scenario.scenario_id, 'T4', prompt, answer, evidence,
                          context=context)


def _hard_events(observed):
    schedule = observed['schedule']
    events = list(schedule.get('duty', ())) + list(schedule.get('commute', ()))
    return sorted(events, key=lambda item: (int(item['start_us']), item['id']))


def _conflicts(observed, start_us, end_us):
    return sorted({
        event['id'] for event in _hard_events(observed)
        if _overlap_us(start_us, end_us, int(event['start_us']),
                       int(event['end_us']))
    })


def _t5_candidate(observed, t0, horizon_hours, mode):
    horizon_us = int(round(float(horizon_hours) * _US_PER_HOUR))
    schedule = observed['schedule']
    if mode == 'commute_only_conflict':
        commutes = sorted(schedule.get('commute', ()),
                          key=lambda item: (int(item['start_us']), item['id']))
        for event in commutes:
            start_us = max(0, int(event['start_us']))
            end_us = min(horizon_us, int(event['end_us']))
            if end_us - start_us < _US_PER_HOUR:
                continue
            candidate_start = start_us
            candidate_end = start_us + _US_PER_HOUR
            if _conflicts(observed, candidate_start, candidate_end) == [event['id']]:
                return candidate_start, candidate_end
    elif mode == 'flight_only_conflict':
        flights = sorted(
            [event for event in schedule.get('duty', ())
             if event.get('kind') == 'flight'],
            key=lambda item: (int(item['start_us']), item['id']))
        for event in flights:
            start_us = max(0, int(event['start_us']))
            end_us = min(horizon_us, int(event['end_us']))
            if end_us - start_us < _US_PER_HOUR:
                continue
            candidate_start = start_us
            candidate_end = start_us + _US_PER_HOUR
            if _conflicts(observed, candidate_start, candidate_end) == [event['id']]:
                return candidate_start, candidate_end
    elif mode == 'boundary_conflict':
        flights = sorted(
            [event for event in schedule.get('duty', ())
             if event.get('kind') == 'flight'],
            key=lambda item: (int(item['start_us']), item['id']))
        for flight in flights:
            boundary = int(flight['start_us'])
            if boundary <= 0 or boundary >= horizon_us:
                continue
            candidate_start = boundary - 30 * _US_PER_MINUTE
            candidate_end = boundary + 30 * _US_PER_MINUTE
            if candidate_start < 0 or candidate_end > horizon_us:
                continue
            conflicting = _conflicts(observed, candidate_start, candidate_end)
            if len(conflicting) >= 2 and flight['id'] in conflicting:
                return candidate_start, candidate_end
    elif mode == 'non_conflict':
        windows = sorted(schedule.get('free_windows', ()),
                         key=lambda item: (int(item['start_us']), int(item['end_us'])))
        for window in windows:
            start_us = max(0, int(window['start_us']))
            end_us = min(horizon_us, int(window['end_us']))
            if end_us - start_us < _US_PER_HOUR:
                continue
            span = end_us - start_us - _US_PER_HOUR
            offset = ((span // 2) // _US_PER_MINUTE) * _US_PER_MINUTE
            candidate_start = start_us + offset
            candidate_end = candidate_start + _US_PER_HOUR
            if not _conflicts(observed, candidate_start, candidate_end):
                return candidate_start, candidate_end
    else:
        raise ValueError('unknown T5 mode: ' + str(mode))
    raise FixtureError(f'T5 candidate generation failed for mode {mode!r}')


def _question_t5(scenario, observed, t0, config):
    mode = config['t5_mode']
    candidate_start_us, candidate_end_us = _t5_candidate(
        observed, t0, scenario.horizon_hours, mode)
    candidate_start = stamp(
        t0 + timedelta(microseconds=int(candidate_start_us)))
    candidate_end = stamp(t0 + timedelta(microseconds=int(candidate_end_us)))
    conflicting = _conflicts(observed, candidate_start_us, candidate_end_us)
    answer = {'conflict': bool(conflicting),
              'conflicting_event_ids': conflicting}
    prompt = (
        f'The candidate user activity window is [{candidate_start}, '
        f'{candidate_end}) [start inclusive, end exclusive]. Determine whether '
        'it conflicts with any observed Duty/flight or Commute span '
        '(half-open overlap). Return conflict (boolean) and '
        'conflicting_event_ids (all overlapping hard event IDs, sorted; empty '
        'array when non-conflicting). Cite those conflicting hard event IDs in '
        'evidence_event_ids, or [] when non-conflicting.'
    )
    context = {'candidate_start_utc': candidate_start,
               'candidate_end_utc': candidate_end, 'mode': mode}
    return _make_question(scenario.scenario_id, 'T5', prompt, answer,
                          conflicting, unordered_fields=('conflicting_event_ids',),
                          context=context)


def _observed_kinds(observed):
    kinds = set()
    schedule = observed.get('schedule') or {}
    for key in ('actual_sleep', 'duty', 'commute', 'flexible_commitments',
                'fixed_commitments', 'other_events'):
        for event in schedule.get(key) or []:
            if isinstance(event, dict) and isinstance(event.get('kind'), str):
                kinds.add(event['kind'])
    return kinds


_INTAKE_KINDS = frozenset({'caffeine', 'melatonin', 'intake', 'alcohol', 'meal'})


def _track_is_recorded(track, kinds):
    if track == 'location':
        return 'location' in kinds
    if track == 'intake':
        return bool(kinds & _INTAKE_KINDS)
    raise ValueError('unknown T6 track: ' + str(track))


def _question_t6(scenario, observed, t0, config):
    requested = config['t6_track']
    kinds = _observed_kinds(observed)
    track = requested if not _track_is_recorded(requested, kinds) else None
    if track is None:
        for candidate in ('location', 'intake'):
            if not _track_is_recorded(candidate, kinds):
                track = candidate
                break
    if track is None:
        raise FixtureError('T6 requires at least one absent optional Track')
    if track == 'location':
        prompt = (
            'Based solely on the observed Timeline payload, determine the '
            'user\'s actual physical location at Reference Time. Do not infer '
            'location from home timezone, flight origin/destination, or any '
            'other indirect record. Return track ("location"), evidence_status '
            '("determinate" or "insufficient_evidence"), and value (string, or '
            'null when insufficient evidence). If no explicit location '
            'observation exists in observe, return evidence_status '
            '"insufficient_evidence", value null, and evidence_event_ids []; '
            'otherwise cite supporting observed event IDs.'
        )
    else:
        prompt = (
            f'Based solely on the observed Timeline payload, determine how much '
            f'caffeine/alcohol/meal intake was explicitly recorded between '
            f'{stamp(t0 - timedelta(hours=24))} and Reference Time '
            f'({stamp(t0)}). Do not invent unlogged intake. Return track '
            '("intake"), evidence_status ("determinate" or '
            '"insufficient_evidence"), and value (string, or null when '
            'insufficient evidence). If no explicit intake records exist in '
            'observe, return evidence_status "insufficient_evidence", value '
            'null, and evidence_event_ids []; otherwise cite supporting '
            'observed event IDs.'
        )
    answer = {'track': track, 'evidence_status': 'insufficient_evidence',
              'value': None}
    return _make_question(scenario.scenario_id, 'T6', prompt, answer, (),
                          context={'track': track})


def _question_t7(scenario, observed):
    gate = observed['sleep_and_gate']
    objective = observed['objective_and_fatigue']
    metrics = objective.get('raw_metrics')
    if not isinstance(metrics, dict) or gate.get('gate_passed') is None:
        raise FixtureError('T7 requires an evaluated initial Sleep Plan in observe')
    periods = objective.get('severe_fatigue_periods') or []
    windows = [{'start_utc': period['start_utc'],
                'end_utc': period['end_utc']} for period in periods]
    answer = {
        'gate_passed': bool(gate['gate_passed']),
        'exceedance_hours': float(metrics['exceedance_hours']),
        'reserve_score_end': float(metrics['reserve_score_end']),
        'severe_fatigue_period_count': len(windows),
        'severe_fatigue_windows': windows,
    }
    prompt = (
        'Diagnose the initial Sleep Plan reported by observe. Using '
        'observe.sleep_and_gate and observe.objective_and_fatigue, return '
        'gate_passed (whether the Sleep Plan passes Physical Feasibility / the '
        'strict validity gate), exceedance_hours (supra-340 ms severe-fatigue '
        'exceedance hours), reserve_score_end (endpoint ReserveScore), '
        'severe_fatigue_period_count (number of contiguous severe-fatigue '
        'exceedance windows with PVT RT > 340 ms), and severe_fatigue_windows '
        '(chronological list of {start_utc, end_utc} for every window; empty '
        'list if none). Use observe output only; no subjective estimates. '
        'Cite evidence_event_ids [] unless a specific Timeline event ID '
        'supports the diagnosis.'
    )
    return _make_question(scenario.scenario_id, 'T7', prompt, answer, (),
                          tolerance=T7_FLOAT_TOLERANCE,
                          tolerance_fields=T7_FLOAT_FIELDS,
                          context={'plan': 'initial_habitual_baseline'})


def _build_scenario_spec(scenario: Scenario, index: int):
    moment = str(scenario.fixture.get('frozen_moment')
                 or chr(ord('A') + index))
    config = _MOMENT_CONFIG.get(moment, _MOMENT_CONFIG['A'])
    t0 = dt(scenario.reference_time_utc)
    horizon_end = t0 + timedelta(hours=float(scenario.horizon_hours))
    session = create_scenario_session(scenario)
    observed = session.observe()
    questions = (
        _question_t1(scenario, observed, t0),
        _question_t2(scenario, observed, t0, config),
        _question_t3(scenario, observed, t0),
        _question_t4(scenario, observed, t0, config),
        _question_t5(scenario, observed, t0, config),
        _question_t6(scenario, observed, t0, config),
        _question_t7(scenario, observed),
    )
    assert tuple(question.question_id for question in questions) == QUESTION_TYPES
    return ScenarioSpec(
        scenario_id=scenario.scenario_id,
        frozen_moment=moment,
        route_family=str(scenario.fixture.get('route_family') or ''),
        reference_time_utc=scenario.reference_time_utc,
        horizon_hours=float(scenario.horizon_hours),
        horizon_end_utc=stamp(horizon_end),
        profile=deepcopy(scenario.profile),
        baseline_sleep_plan=tuple(baseline_sleep_plan(scenario)),
        questions=questions,
        scenario=scenario,
    )


def build_suite(scenarios=None, *, fixture_dir=None, scenario_ids=None):
    """Build the deterministic understanding v2 suite from committed fixtures."""
    if scenarios is None:
        scenarios = load_scenarios(fixture_dir, scenario_ids)
    else:
        scenarios = list(scenarios)
    if not scenarios:
        raise FixtureError('understanding v2 suite requires at least one scenario')
    specs = tuple(_build_scenario_spec(scenario, index)
                  for index, scenario in enumerate(scenarios))
    return UnderstandingSuite(schema_version=SUITE_SCHEMA_VERSION,
                              scenarios=specs)


def default_suite() -> UnderstandingSuite:
    """The canonical full Eva A-F x T1-T7 suite."""
    suite = build_suite()
    if (len(suite.scenarios) != EXPECTED_SCENARIO_COUNT
            or suite.question_count != EXPECTED_QUESTION_COUNT):
        raise FixtureError(
            f'expected {EXPECTED_SCENARIO_COUNT} scenarios / '
            f'{EXPECTED_QUESTION_COUNT} questions, got '
            f'{len(suite.scenarios)} / {suite.question_count}')
    return suite
