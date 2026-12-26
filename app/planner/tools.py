"""Deterministic planner tool executors and OpenAI-compatible JSON schemas.

This module is the pure deterministic tool layer for the upcoming scheduling
agent and the ``understanding`` / ``landscape`` evaluation sandboxes.  It
exposes exactly five tools:

- ``observe``: five-block structured summary of the current timeline, sleep
  plan/gate, objective metrics, severe-fatigue periods and Waking Landscape;
- ``inspect_landscape``: 15-minute local-window terrain sampling;
- ``modify_landscape``: named reversible pull CRUD plus baseline changes with
  outside-personal-waking-domain conflict rejection;
- ``modify_sleep``: set/update the sleep draft seed (optimization initial
  value only; never changes the landscape);
- ``search``: landscape-guided deterministic solver, defaulting to warm start
  (bounded repair -> discrete search -> continuous polish) when a sleep
  arrangement/draft exists, otherwise enhanced cold start.

There are no HTTP routes, no LLM loops, no RNG, no wall-clock cutoffs and no
calls to the passive instinctive simulator in this module.  Every executor
returns plain JSON-serializable dictionaries.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import math
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.contracts.time import dt, stamp
from app.evaluation.constants import (
    DUTY_EVENT_KINDS,
    PVT_IMPAIRMENT_RT_MS,
    W_LOCAL_DAY_END_HOUR,
    W_LOCAL_DAY_START_HOUR,
)

from .event_search import (
    EventCandidate,
    EventSearchConfig,
    EventSearchMetrics,
    EventSearchResult,
    _free_spans,
    _metrics_from_evaluation,
    run_event_search,
)
from .fast_kernel import FastKernel
from .landscape import (
    SchedulingLandscape,
    SmoothPull,
    TAU_PRESETS,
    geometry_from_kernel,
    intent_objective_for_evaluation,
    remove_pull,
    reset_landscape,
    sample_landscape_window,
    upsert_pull,
    validate_landscape,
)
from .pareto import dominates, min_max_normalize, utopia_distance
from .warm_start import (
    CooperativeRefinementConfig,
    WarmStartSeed,
    continuous_cooperative_refine,
    warm_blocks_from_dicts,
)

__all__ = [
    'TOOL_NAMES',
    'TOOL_SCHEMAS',
    'TOOL_SCHEMA_BY_NAME',
    'PLANNER_TOOL_SCHEMAS',
    'TOOL_EXECUTORS',
    'PlannerToolSession',
    'PlannerToolbox',
    'SchedulingToolbox',
    'ToolSession',
    'PlannerTools',
    'get_tool_schemas',
    'execute_tool',
    'run_tool',
    'dispatch_tool',
    'observe',
    'inspect_landscape',
    'modify_landscape',
    'modify_sleep',
    'search',
    'tool_observe',
    'tool_inspect_landscape',
    'tool_modify_landscape',
    'tool_modify_sleep',
    'tool_search',
]

TOOL_NAMES = (
    'observe',
    'inspect_landscape',
    'modify_landscape',
    'modify_sleep',
    'search',
)

_US_PER_MINUTE = 60_000_000
_US_PER_HOUR = 3_600_000_000
_DEFAULT_MAX_EVALUATIONS = 240
_DEFAULT_STEP_MINUTES = 15.0


# ---------------------------------------------------------------------------
# OpenAI-compatible JSON tool schemas
# ---------------------------------------------------------------------------
TOOL_SCHEMAS = [
    {
        'type': 'function',
        'function': {
            'name': 'observe',
            'description': (
                'Return a deterministic five-block structured summary: timeline '
                'profile, completed Actual Sleep history, free windows plus '
                'duty/commute/flexible schedule, current sleep blocks and physical '
                'gate diagnostics, objective 3D metrics with severe-fatigue '
                'periods, baseline parameters and all active Waking Landscape pulls.'),
            'parameters': {
                'type': 'object',
                'properties': {},
                'additionalProperties': False,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'inspect_landscape',
            'description': (
                'Sample the composed Waking Landscape terrain every '
                'step_minutes inside a local wall-clock window in an IANA '
                'timezone.'),
            'parameters': {
                'type': 'object',
                'properties': {
                    'start_local': {'type': 'string',
                                    'description': 'Local start ISO time'},
                    'end_local': {'type': 'string',
                                  'description': 'Local end ISO time'},
                    'timezone': {'type': 'string',
                                 'description': 'IANA timezone name'},
                    'start_utc': {'type': 'string',
                                  'description': 'UTC start ISO time'},
                    'end_utc': {'type': 'string',
                                'description': 'UTC end ISO time'},
                    'start_us': {'type': 'integer',
                                 'description': 'Horizon-relative start'},
                    'end_us': {'type': 'integer',
                               'description': 'Horizon-relative end'},
                    'step_minutes': {'type': 'number', 'default': 15,
                                     'exclusiveMinimum': 0},
                },
                'additionalProperties': False,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'modify_landscape',
            'description': (
                'Modify the Waking Landscape: upsert or remove a named '
                'SmoothPull, reset all pulls, or set baseline parameters. '
                'A pull whose target window is 100% covered by the union of '
                'Duty/Flight/Commute spans is rejected with an explicit '
                'outside_personal_waking_domain conflict diagnostic. Fixed '
                'Commitments stay inside the personal waking domain and '
                'accept peak/valley pulls; partial Duty/Flight/Commute '
                'overlap is written intact with a coverage diagnostic.'),
            'parameters': {
                'type': 'object',
                'properties': {
                    'action': {
                        'type': 'string',
                        'enum': ['upsert_pull', 'remove_pull', 'reset',
                                 'set_baseline'],
                    },
                    'pull_id': {'type': 'string'},
                    'start_local': {'type': 'string'},
                    'end_local': {'type': 'string'},
                    'timezone': {'type': 'string'},
                    'start_utc': {'type': 'string'},
                    'end_utc': {'type': 'string'},
                    'start_us': {'type': 'integer'},
                    'end_us': {'type': 'integer'},
                    'target_pct': {'type': 'number',
                                   'minimum': 0, 'maximum': 200},
                    'slope': {'type': 'string',
                              'enum': ['sharp', 'medium', 'gentle'],
                              'default': 'medium'},
                    'tau_hours': {'type': 'number', 'exclusiveMinimum': 0},
                    'evidence_id': {'type': 'string'},
                    'inferred': {'type': 'boolean', 'default': False},
                    'baseline_mode': {
                        'type': 'string',
                        'enum': ['local_daytime', 'home_daytime'],
                    },
                    'edge_tau_hours': {'type': 'number',
                                       'exclusiveMinimum': 0},
                },
                'required': ['action'],
                'additionalProperties': False,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'modify_sleep',
            'description': (
                'Set or update the sleep draft seed with optional pinned '
                'block indices. The draft is an optimization warm-start '
                'initial value only and never modifies the Waking Landscape.'),
            'parameters': {
                'type': 'object',
                'properties': {
                    'blocks': {
                        'type': 'array',
                        'items': {
                            'type': 'object',
                            'properties': {
                                'start_utc': {'type': 'string'},
                                'end_utc': {'type': 'string'},
                                'start_local': {'type': 'string'},
                                'end_local': {'type': 'string'},
                                'timezone': {'type': 'string'},
                                'start_us': {'type': 'integer'},
                                'end_us': {'type': 'integer'},
                                'role': {
                                    'type': 'string',
                                    'enum': ['main', 'nap', 'strategic_nap',
                                             'main_sleep'],
                                },
                            },
                            'additionalProperties': True,
                        },
                    },
                    'pinned': {
                        'type': 'array',
                        'items': {'type': 'integer', 'minimum': 0},
                    },
                    'pinned_block_indices': {
                        'type': 'array',
                        'items': {'type': 'integer', 'minimum': 0},
                    },
                    'seed_id': {'type': 'string'},
                    'source': {
                        'type': 'string',
                        'enum': ['model_draft', 'user_accepted'],
                    },
                    'timezone': {'type': 'string'},
                    'allow_shift': {'type': 'boolean'},
                    'allow_resize': {'type': 'boolean'},
                    'allow_split': {'type': 'boolean'},
                    'allow_delete': {'type': 'boolean'},
                    'allow_role_change': {'type': 'boolean'},
                    'min_continuous_main_minutes': {'type': 'number',
                                                    'exclusiveMinimum': 0},
                },
                'required': ['blocks'],
                'additionalProperties': True,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'search',
            'description': (
                'Run the landscape-guided deterministic solver. Defaults to '
                'warm start (bounded repair -> discrete hot search -> '
                'continuous cooperative polish) when a sleep draft or current '
                'sleep arrangement exists, and to enhanced cold start when no '
                'sleep arrangement exists or cold_start=true. Returns a main '
                'recommendation, deduplicated lifestyle alternatives and '
                'both objective and intent metric columns.'),
            'parameters': {
                'type': 'object',
                'properties': {
                    'cold_start': {'type': 'boolean', 'default': False},
                    'max_evaluations': {
                        'type': 'integer', 'minimum': 1,
                        'default': _DEFAULT_MAX_EVALUATIONS,
                    },
                    'max_proposals_per_parent': {
                        'type': 'integer', 'minimum': 0, 'default': 20,
                    },
                    'refine_evaluations': {
                        'type': 'integer', 'minimum': 1, 'default': 30,
                    },
                },
                'additionalProperties': False,
            },
        },
    },
]

TOOL_SCHEMA_BY_NAME = {
    schema['function']['name']: schema for schema in TOOL_SCHEMAS
}
PLANNER_TOOL_SCHEMAS = TOOL_SCHEMAS


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return a deep copy of the standard OpenAI-compatible tool schema list."""
    return deepcopy(TOOL_SCHEMAS)


# ---------------------------------------------------------------------------
# Time, seed and landscape serialization helpers
# ---------------------------------------------------------------------------
def _relative_us(instant: datetime, origin: datetime) -> int:
    delta = instant - origin
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def _iso_utc(t0: datetime, rel_us: int) -> str:
    return stamp(t0 + timedelta(microseconds=int(rel_us)))


def _parse_datetime_value(value: Any, *, timezone_name: str | None
                          ) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        parsed = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
    else:
        raise ValueError('time value must be an ISO string or datetime')
    if parsed.tzinfo is None:
        zone = ZoneInfo(timezone_name or 'UTC')
        parsed = parsed.replace(tzinfo=zone)
    return parsed.astimezone(timezone.utc)


def _parse_local_value(value: Any, timezone_name: str,
                       reference: datetime) -> datetime:
    """Parse local wall time; bare HH:MM uses the reference local date."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=ZoneInfo(timezone_name)).astimezone(
                timezone.utc)
        return value.astimezone(timezone.utc)
    if not isinstance(value, str) or not value.strip():
        raise ValueError('local time value must be a non-empty string')
    text = value.strip()
    zone = ZoneInfo(timezone_name)
    if 'T' not in text and len(text) <= 5 and ':' in text:
        hour, minute = text.split(':', 1)
        local_ref = reference.astimezone(zone)
        parsed = datetime(local_ref.year, local_ref.month, local_ref.day,
                          int(hour), int(minute), tzinfo=zone)
        return parsed.astimezone(timezone.utc)
    parsed = datetime.fromisoformat(text.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=zone)
    return parsed.astimezone(timezone.utc)


def _resolve_interval(kernel: FastKernel, args: Mapping[str, Any], *,
                      default_timezone: str,
                      prefix: str = '',
                      require: bool = True
                      ) -> dict[str, Any] | None:
    """Resolve a local/UTC/relative interval to horizon-relative microseconds."""
    t0 = kernel.t0

    def pick(name: str):
        return args.get(f'{prefix}{name}', args.get(name))

    if pick('start_us') is not None or pick('end_us') is not None:
        start_us = pick('start_us')
        end_us = pick('end_us')
        if start_us is None or end_us is None:
            if require:
                raise ValueError('start_us and end_us must be supplied together')
            return None
        if isinstance(start_us, bool) or not isinstance(start_us, int) \
                or isinstance(end_us, bool) or not isinstance(end_us, int):
            raise ValueError('start_us/end_us must be integers')
        return {
            'start_us': int(start_us),
            'end_us': int(end_us),
            'start_utc': _iso_utc(t0, int(start_us)),
            'end_utc': _iso_utc(t0, int(end_us)),
            'timezone': args.get('timezone', default_timezone),
        }
    timezone_name = str(pick('timezone') or default_timezone)
    if pick('start_local') is not None or pick('end_local') is not None:
        start_raw = pick('start_local')
        end_raw = pick('end_local')
        if start_raw is None or end_raw is None:
            if require:
                raise ValueError(
                    'start_local and end_local must be supplied together')
            return None
        zone = ZoneInfo(timezone_name)
        start = _parse_local_value(start_raw, timezone_name, kernel.t0)
        end = _parse_local_value(end_raw, timezone_name, kernel.t0)
        if 'T' not in str(start_raw) and len(str(start_raw).strip()) <= 5 \
                and end <= start:
            end = end + timedelta(days=1)
        return {
            'start_us': _relative_us(start, t0),
            'end_us': _relative_us(end, t0),
            'start_utc': stamp(start),
            'end_utc': stamp(end),
            'timezone': timezone_name,
            'zone': zone,
        }
    if pick('start_utc') is not None or pick('end_utc') is not None:
        start_raw = pick('start_utc')
        end_raw = pick('end_utc')
        if start_raw is None or end_raw is None:
            if require:
                raise ValueError(
                    'start_utc and end_utc must be supplied together')
            return None
        start = _parse_datetime_value(start_raw, timezone_name=None)
        end = _parse_datetime_value(end_raw, timezone_name=None)
        return {
            'start_us': _relative_us(start, t0),
            'end_us': _relative_us(end, t0),
            'start_utc': stamp(start),
            'end_utc': stamp(end),
            'timezone': timezone_name,
        }
    if pick('start') is not None or pick('end') is not None:
        start_raw = pick('start')
        end_raw = pick('end')
        if start_raw is None or end_raw is None:
            if require:
                raise ValueError('start and end must be supplied together')
            return None
        def parse_generic(raw):
            if isinstance(raw, str):
                text = raw.strip()
                if text.endswith('Z') or ('+' in text[10:] if len(text) > 10
                                          else False):
                    return _parse_datetime_value(raw, timezone_name=None)
                parsed = datetime.fromisoformat(text.replace('Z', '+00:00'))
                if parsed.tzinfo is not None:
                    return parsed.astimezone(timezone.utc)
                return _parse_local_value(raw, timezone_name, kernel.t0)
            return _parse_datetime_value(raw, timezone_name=None)
        start = parse_generic(start_raw)
        end = parse_generic(end_raw)
        return {
            'start_us': _relative_us(start, t0),
            'end_us': _relative_us(end, t0),
            'start_utc': stamp(start),
            'end_utc': stamp(end),
            'timezone': timezone_name,
        }
    if require:
        raise ValueError(
            'interval requires start_local/end_local, start_utc/end_utc, '
            'start_us/end_us or start/end')
    return None


def _slope_name_for_tau(tau_hours: float) -> str | None:
    for name, value in TAU_PRESETS.items():
        if abs(float(tau_hours) - float(value)) < 1e-9:
            return name
    return None


def _serialize_pull(pull: SmoothPull) -> dict[str, Any]:
    tau_hours = pull.tau_us / _US_PER_HOUR
    return {
        'pull_id': pull.pull_id,
        'start_us': pull.start_us,
        'end_us': pull.end_us,
        'tau_us': pull.tau_us,
        'tau_hours': tau_hours,
        'slope': _slope_name_for_tau(tau_hours),
        'target_pct': pull.target_pct,
        'evidence_id': pull.evidence_id,
        'inferred': pull.inferred,
    }


def _serialize_landscape(landscape: SchedulingLandscape) -> dict[str, Any]:
    baseline = {
        'baseline_mode': landscape.baseline_mode,
        'edge_tau_hours': landscape.edge_tau_hours,
        'curve': 'double_sigmoid_daytime',
        'day_start_hour': float(W_LOCAL_DAY_START_HOUR),
        'day_end_hour': float(W_LOCAL_DAY_END_HOUR),
        'band_count': len(landscape.bands),
        'attendance_count': len(landscape.attendance),
    }
    return {
        'version': landscape.version,
        'snapshot_id': landscape.snapshot_id,
        'baseline_mode': landscape.baseline_mode,
        'edge_tau_hours': landscape.edge_tau_hours,
        'baseline': baseline,
        'pulls': [_serialize_pull(pull) for pull in landscape.pulls],
        'bands': [
            {
                'start_us': band.start_us,
                'end_us': band.end_us,
                'density_pct': band.density_pct,
                'evidence_id': band.evidence_id,
            }
            for band in landscape.bands
        ],
        'attendance': [
            {
                'event_id': condition.event_id,
                'max_missed_min': condition.max_missed_min,
                'evidence_id': condition.evidence_id,
            }
            for condition in landscape.attendance
        ],
    }


def _serialize_seed(seed: WarmStartSeed) -> dict[str, Any]:
    return {
        'seed_id': seed.seed_id,
        'source': seed.source,
        'snapshot_id': seed.snapshot_id,
        'blocks': [
            {
                'start_utc': block.start_utc,
                'end_utc': block.end_utc,
                'role': block.role,
            }
            for block in seed.blocks
        ],
        'pinned_block_indices': list(seed.pinned_block_indices),
        'authority': dict(seed.authority),
        'min_continuous_main_minutes': seed.min_continuous_main_minutes,
    }


def _merge_arguments(arguments: Mapping[str, Any] | None,
                     kwargs: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(arguments or {})
    for key, value in kwargs.items():
        if key in merged:
            raise ValueError(f'argument {key!r} supplied twice')
        merged[key] = value
    return merged


_EVENT_METADATA_KEYS = (
    'timezone', 'role', 'source', 'origin', 'destination',
    'origin_timezone', 'destination_timezone', 'flight_id', 'duty_code',
    'label', 'code', 'location', 'locked',
)


def _serialize_event_span(kernel: FastKernel, raw: Mapping[str, Any],
                          kind: str) -> dict[str, Any]:
    start = dt(raw['start_utc'])
    end = dt(raw['end_utc'])
    start_us = _relative_us(start, kernel.t0)
    end_us = _relative_us(end, kernel.t0)
    payload = {
        'id': str(raw.get('id', 'event')),
        'kind': kind,
        'raw_kind': str(raw.get('kind', 'event')),
        'start_us': start_us,
        'end_us': end_us,
        'start_utc': stamp(start),
        'end_utc': stamp(end),
        'duration_minutes': (end_us - start_us) / _US_PER_MINUTE,
    }
    # Additive read-only metadata (timezone, role, flight origin/destination,
    # source, ...) so observe can answer cross-timezone and Duty questions
    # without reaching outside the deterministic tool payload.
    for key in _EVENT_METADATA_KEYS:
        if key in raw and raw[key] is not None:
            payload[key] = raw[key]
    return payload


def _severity_periods(t0: datetime, starts: Sequence[int],
                      ends: Sequence[int], rts: Sequence[float]
                      ) -> list[dict[str, Any]]:
    periods: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for start, end, rt in zip(starts, ends, rts):
        if float(rt) <= PVT_IMPAIRMENT_RT_MS:
            if current is not None:
                periods.append(current)
                current = None
            continue
        start_us, end_us = int(start), int(end)
        if current is not None and start_us <= current['end_us']:
            current['end_us'] = max(current['end_us'], end_us)
            current['max_rt_ms'] = max(current['max_rt_ms'], float(rt))
            current['_sum_rt'] += float(rt)
            current['_count'] += 1
        else:
            if current is not None:
                periods.append(current)
            current = {
                'start_us': start_us, 'end_us': end_us,
                'max_rt_ms': float(rt), '_sum_rt': float(rt), '_count': 1,
            }
    if current is not None:
        periods.append(current)
    result: list[dict[str, Any]] = []
    for period in periods:
        start_us = int(period['start_us'])
        end_us = int(period['end_us'])
        result.append({
            'start_us': start_us,
            'end_us': end_us,
            'start_utc': _iso_utc(t0, start_us),
            'end_utc': _iso_utc(t0, end_us),
            'duration_minutes': (end_us - start_us) / _US_PER_MINUTE,
            'max_rt_ms': float(period['max_rt_ms']),
            'mean_rt_ms': float(period['_sum_rt']) / max(1, period['_count']),
        })
    return result


def _payload_metrics(candidate: EventCandidate,
                     intent_hours: float | None) -> dict[str, Any]:
    metrics = candidate.metrics
    raw = {
        'w_eff': float(metrics.w_eff),
        'exceedance_hours': float(metrics.exceedance_hours),
        'reserve_score_end': float(metrics.reserve_score_end),
    }
    weighted = (float(metrics.w_eff) if intent_hours is None
                else float(intent_hours))
    intent = {
        'intent_weighted_waking_hours': weighted,
        'exceedance_hours': float(metrics.exceedance_hours),
        'reserve_score_end': float(metrics.reserve_score_end),
    }
    return {
        'objective': raw,
        'raw_metrics': dict(raw),
        'raw_objective': [raw['w_eff'], -raw['exceedance_hours'],
                          raw['reserve_score_end']],
        'intent': intent,
        'intent_metrics': dict(intent),
        'intent_objective': [weighted, -raw['exceedance_hours'],
                             raw['reserve_score_end']],
    }


def _frontier_items(items: Sequence[Any],
                    vector_of) -> list[Any]:
    vectors = [tuple(float(value) for value in vector_of(item))
               for item in items]
    result = []
    for index, item in enumerate(items):
        dominated = False
        for other_index, other in enumerate(items):
            if other_index == index:
                continue
            if dominates(vectors[other_index], vectors[index]):
                dominated = True
                break
        if not dominated:
            result.append(item)
    return result


def _pick_balanced(items: Sequence[Any], vector_of) -> Any | None:
    if not items:
        return None
    vectors = [tuple(float(value) for value in vector_of(item))
               for item in items]
    normalized = min_max_normalize(vectors)
    distances = [utopia_distance(row) for row in normalized]
    best = min(range(len(items)), key=lambda index: (
        distances[index],
        tuple(-value for value in vectors[index]),
        getattr(items[index], 'signature', str(index)),
    ))
    return items[best]


def _extreme_pick(items: Sequence[Any], vector_of, dimensions: Sequence[int]
                  ) -> Any | None:
    if not items:
        return None
    vectors = [tuple(float(value) for value in vector_of(item))
               for item in items]
    primary = dimensions[0]
    remaining = tuple(dimensions[1:])
    best = min(range(len(items)), key=lambda index: (
        -vectors[index][primary],
        tuple(-vectors[index][other] for other in remaining),
        getattr(items[index], 'signature', str(index)),
    ))
    return items[best]


# ---------------------------------------------------------------------------
# Stateful deterministic tool session
# ---------------------------------------------------------------------------
class PlannerToolSession:
    """Deterministic stateful session for the five planner tools.

    The session owns the read-only timeline snapshot, the current Waking
    Landscape and the current sleep draft/arrangement.  No tool mutates the
    input snapshot and no tool calls an LLM, random source or the passive
    instinctive simulator.
    """

    def __init__(
        self,
        timeline_snapshot: Mapping[str, Any],
        *,
        reference_time_utc: str | datetime | None = None,
        horizon_hours: float | None = None,
        physiology_config: Any = None,
        enable_sleep_inertia: bool = True,
        landscape: SchedulingLandscape | None = None,
        sleep_draft: WarmStartSeed | None = None,
        initial_sleep_blocks: Sequence[Mapping[str, Any]] | None = None,
        timezone_name: str | None = None,
    ):
        if not isinstance(timeline_snapshot, Mapping):
            raise TypeError('timeline_snapshot must be a mapping')
        self.timeline_snapshot = deepcopy(dict(timeline_snapshot))
        if reference_time_utc is None:
            reference_time_utc = (
                self.timeline_snapshot.get('now_utc')
                or self.timeline_snapshot.get('reference_time_utc'))
        if reference_time_utc is None:
            raise ValueError('reference_time_utc is required')
        self.kernel = FastKernel(
            deepcopy(self.timeline_snapshot),
            reference_time_utc=stamp(reference_time_utc),
            horizon_hours=(float(horizon_hours) if horizon_hours is not None
                           else self._infer_horizon_hours(timeline_snapshot,
                                                          reference_time_utc)),
            physiology_config=physiology_config,
            enable_sleep_inertia=enable_sleep_inertia,
        )
        self.reference_time_utc = stamp(self.kernel.t0)
        self.horizon_hours = float(self.kernel.horizon_hours)
        self.geometry = geometry_from_kernel(self.kernel)
        self.timezone_name = str(
            timezone_name or self.kernel.profile.get('home_timezone') or 'UTC')
        snapshot_id = (self.geometry.snapshot_id
                       or str(self.timeline_snapshot.get('snapshot_id')
                              or 'local-snapshot'))
        self.snapshot_id = snapshot_id
        if landscape is None:
            self.landscape = SchedulingLandscape(
                version=1, snapshot_id=snapshot_id)
        else:
            if not isinstance(landscape, SchedulingLandscape):
                raise TypeError('landscape must be a SchedulingLandscape')
            validate_landscape(landscape, self.geometry)
            self.landscape = landscape
        self.sleep_draft: WarmStartSeed | None = None
        self.last_search_result: EventSearchResult | None = None
        self._turn = 0
        if sleep_draft is not None:
            if not isinstance(sleep_draft, WarmStartSeed):
                raise TypeError('sleep_draft must be a WarmStartSeed')
            self.sleep_draft = sleep_draft
        elif initial_sleep_blocks is not None:
            result = self._set_sleep_blocks(
                blocks=list(initial_sleep_blocks),
                arguments={},
                seed_id='sleep-draft-0',
            )
            if not result.get('ok'):
                raise ValueError(result.get('error', 'invalid sleep draft'))

    @staticmethod
    def _infer_horizon_hours(snapshot: Mapping[str, Any],
                             reference_time_utc: Any) -> float:
        hint = snapshot.get('horizon_end_utc')
        if isinstance(hint, str) and hint.strip():
            start = (reference_time_utc if isinstance(reference_time_utc,
                                                      datetime)
                     else dt(str(reference_time_utc)))
            end = dt(hint)
            hours = (end - start).total_seconds() / 3600.0
            if hours > 0:
                return hours
        return 48.0

    # -- public method surface ---------------------------------------------
    def execute(self, tool_name: str,
                arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if tool_name not in TOOL_NAMES:
            raise ValueError(f'unknown planner tool {tool_name!r}')
        method = getattr(self, tool_name)
        try:
            return method(dict(arguments or {}))
        except (ValueError, TypeError, KeyError, ZoneInfoNotFoundError) as exc:
            return {
                'ok': False,
                'tool': tool_name,
                'status': 'error',
                'error': str(exc),
            }

    call_tool = execute
    execute_tool = execute

    # ------------------------------------------------------------------
    # observe
    # ------------------------------------------------------------------
    def observe(self, arguments: Mapping[str, Any] | None = None,
                **kwargs: Any) -> dict[str, Any]:
        args = _merge_arguments(arguments, kwargs)
        if args:
            raise ValueError(f'observe accepts no arguments, got {sorted(args)}')
        kernel = self.kernel
        timeline = self.timeline_snapshot
        duty: list[dict[str, Any]] = []
        commute: list[dict[str, Any]] = []
        flexible: list[dict[str, Any]] = []
        fixed: list[dict[str, Any]] = []
        other_events: list[dict[str, Any]] = []
        actual_sleep: list[dict[str, Any]] = []
        for raw in kernel.events:
            kind = str(raw.get('kind', 'event'))
            payload = _serialize_event_span(kernel, raw, kind)
            if kind in DUTY_EVENT_KINDS:
                if kind == 'commute':
                    commute.append(payload)
                else:
                    duty.append(payload)
            elif kind == 'commitment':
                if raw.get('locked', True):
                    fixed.append(payload)
                else:
                    flexible.append(payload)
            else:
                other_events.append(payload)
            if kind == 'sleep_actual':
                actual_sleep.append(payload)
        actual_sleep.sort(key=lambda item: (item['start_us'], item['id']))
        free_windows = [
            {
                'start_us': int(start),
                'end_us': int(end),
                'start_utc': _iso_utc(kernel.t0, int(start)),
                'end_utc': _iso_utc(kernel.t0, int(end)),
                'duration_minutes': (int(end) - int(start)) / _US_PER_MINUTE,
            }
            for start, end in _free_spans(kernel)
        ]
        schedule_block = {
            'block': 'schedule',
            'free_windows': free_windows,
            'actual_sleep': actual_sleep,
            'duty': duty,
            'commute': commute,
            'flexible_commitments': flexible,
            'fixed_commitments': fixed,
            'other_events': other_events,
        }

        sleep_blocks: list[dict[str, Any]] = []
        evaluation = None
        evaluation_error: str | None = None
        if self.sleep_draft is not None:
            for index, block in enumerate(self.sleep_draft.blocks):
                start = dt(block.start_utc)
                end = dt(block.end_utc)
                sleep_blocks.append({
                    'index': index,
                    'id': f'sleep-draft-{index + 1}',
                    'start_utc': block.start_utc,
                    'end_utc': block.end_utc,
                    'start_us': _relative_us(start, kernel.t0),
                    'end_us': _relative_us(end, kernel.t0),
                    'duration_minutes': (end - start).total_seconds() / 60.0,
                    'role': block.role,
                    'pinned': index in self.sleep_draft.pinned_block_indices,
                })
            raw_blocks = [
                {
                    'id': f'sleep-draft-{index + 1}',
                    'start_utc': block.start_utc,
                    'end_utc': block.end_utc,
                    'role': block.role,
                    'timezone': self.timezone_name,
                }
                for index, block in enumerate(self.sleep_draft.blocks)
            ]
            try:
                evaluation = kernel.evaluate(raw_blocks)
            except ValueError as exc:
                evaluation_error = str(exc)
        gate_block: dict[str, Any] = {
            'block': 'sleep_and_gate',
            'has_sleep_plan': self.sleep_draft is not None,
            'sleep_blocks': sleep_blocks,
            'gate_passed': (None if evaluation is None
                            else bool(evaluation.gate_passed)),
            'failure_codes': [],
            'block_diagnostics': [],
        }
        if self.sleep_draft is not None:
            gate_block['seed'] = _serialize_seed(self.sleep_draft)
        if evaluation_error is not None:
            gate_block['evaluation_error'] = evaluation_error
        if evaluation is not None:
            failure_codes = sorted({
                code for block_codes in evaluation.block_failure_codes
                for code in (block_codes or ())})
            gate_block['failure_codes'] = failure_codes
            gate_block['criteria'] = dict(evaluation.gate_criteria)
            gate_block['block_diagnostics'] = [
                {
                    'index': index,
                    'planned_hours': float(evaluation.block_planned_hours[index]),
                    'spontaneous_duration_hours': (
                        None if evaluation.block_spontaneous_hours[index] is None
                        else float(evaluation.block_spontaneous_hours[index])),
                    'sol_minutes': float(evaluation.block_sol_minutes[index]),
                    'track': str(evaluation.block_tracks[index]),
                    'failure_codes': list(evaluation.block_failure_codes[index]
                                          or ()),
                }
                for index in range(len(evaluation.block_planned_hours))
            ]

        objective_block: dict[str, Any] = {
            'block': 'objective_and_fatigue',
            'raw_metrics': None,
            'severe_fatigue_periods': [],
        }
        if evaluation is not None:
            objective_block['raw_metrics'] = {
                'w_eff': float(evaluation.w_eff),
                'exceedance_hours': float(evaluation.supra_exceedance_hours),
                'reserve_score_end': (float(evaluation.reserve_score[-1])
                                      if len(evaluation.reserve_score)
                                      else 0.0),
            }
            objective_block['severe_fatigue_periods'] = _severity_periods(
                kernel.t0, evaluation.sample_starts_us,
                evaluation.sample_ends_us, evaluation.sample_rt_ms)

        landscape = self.landscape
        baseline_block = {
            'block': 'landscape_baseline',
            **_serialize_landscape(landscape)['baseline'],
            'snapshot_id': landscape.snapshot_id,
            'one_line': (
                f"baseline_mode={landscape.baseline_mode} "
                f"edge_tau_hours={landscape.edge_tau_hours:g} "
                f"daytime={float(W_LOCAL_DAY_START_HOUR):g}:00-"
                f"{float(W_LOCAL_DAY_END_HOUR):g}:00 (double_sigmoid) "
                f"bands={len(landscape.bands)} "
                f"attendance={len(landscape.attendance)}"),
        }
        pulls_block = {
            'block': 'landscape_pulls',
            'pull_count': len(landscape.pulls),
            'pulls': [_serialize_pull(pull) for pull in landscape.pulls],
        }
        blocks = [schedule_block, gate_block, objective_block,
                  baseline_block, pulls_block]
        return {
            'ok': True,
            'tool': 'observe',
            'snapshot_id': self.snapshot_id,
            'reference_time_utc': self.reference_time_utc,
            'horizon_hours': self.horizon_hours,
            'horizon_end_utc': stamp(kernel.end),
            'profile': deepcopy(
                self.timeline_snapshot.get('profile') or kernel.profile),
            'blocks': blocks,
            'schedule': schedule_block,
            'sleep_and_gate': gate_block,
            'objective_and_fatigue': objective_block,
            'landscape_baseline': baseline_block,
            'landscape_pulls': pulls_block,
            'landscape': _serialize_landscape(landscape),
        }

    # ------------------------------------------------------------------
    # inspect_landscape
    # ------------------------------------------------------------------
    def inspect_landscape(self, arguments: Mapping[str, Any] | None = None,
                          **kwargs: Any) -> dict[str, Any]:
        args = _merge_arguments(arguments, kwargs)
        allowed = {
            'start_local', 'end_local', 'timezone', 'start_utc', 'end_utc',
            'start_us', 'end_us', 'start', 'end', 'step_minutes',
        }
        unknown = sorted(set(args) - allowed)
        if unknown:
            raise ValueError(f'unknown inspect_landscape arguments: {unknown}')
        interval = _resolve_interval(
            self.kernel, args, default_timezone=self.timezone_name)
        assert interval is not None
        step_minutes = args.get('step_minutes', _DEFAULT_STEP_MINUTES)
        start_us = int(interval['start_us'])
        end_us = int(interval['end_us'])
        if start_us < 0 or end_us > self.kernel.horizon_us:
            return {
                'ok': False,
                'tool': 'inspect_landscape',
                'status': 'out_of_horizon',
                'error': (
                    f'window [{start_us}, {end_us}) lies outside horizon '
                    f'[0, {self.kernel.horizon_us})'),
                'start_us': start_us,
                'end_us': end_us,
                'landscape': _serialize_landscape(self.landscape),
            }
        samples = sample_landscape_window(
            self.landscape, self.geometry, start_us, end_us,
            step_minutes=step_minutes)
        zone = ZoneInfo(str(interval.get('timezone', self.timezone_name)))
        payload = []
        for sample in samples:
            instant = self.kernel.t0 + timedelta(microseconds=sample.t_us)
            local = instant.astimezone(zone)
            payload.append({
                't_us': sample.t_us,
                't_utc': stamp(instant),
                'local_time': local.isoformat(),
                'base_pct': sample.base_pct,
                'composed_pct': sample.composed_pct,
                'delta_pct': sample.delta_pct,
            })
        return {
            'ok': True,
            'tool': 'inspect_landscape',
            'timezone': str(interval.get('timezone', self.timezone_name)),
            'start_utc': interval['start_utc'],
            'end_utc': interval['end_utc'],
            'start_us': start_us,
            'end_us': end_us,
            'step_minutes': float(step_minutes),
            'sample_count': len(payload),
            'samples': payload,
            'landscape': _serialize_landscape(self.landscape),
        }

    # ------------------------------------------------------------------
    # modify_landscape
    # ------------------------------------------------------------------
    def _non_personal_events(self) -> list[dict[str, Any]]:
        """Return the deduplicated Duty/Flight/Commute rejection spans.

        Only ``DUTY_EVENT_KINDS`` form the non-personal waking-domain
        boundary for ``modify_landscape``. Fixed Commitments remain inside
        the personal waking domain M and stay non-sleepable only in the
        Physical Feasibility Gate.
        """
        events: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        horizon_us = int(self.kernel.horizon_us)
        for raw in self.kernel.events:
            kind = str(raw.get('kind', 'event'))
            if kind not in DUTY_EVENT_KINDS:
                continue
            payload = _serialize_event_span(self.kernel, raw, kind)
            payload['hard_reason'] = 'commute' if kind == 'commute' else kind
            clipped_start = max(0, int(payload['start_us']))
            clipped_end = min(horizon_us, int(payload['end_us']))
            if clipped_end <= clipped_start:
                continue
            key = (payload['id'], kind, payload['start_us'], payload['end_us'])
            if key in seen:
                continue
            seen.add(key)
            events.append(payload)
        events.sort(key=lambda item: (item['start_us'], item['end_us'],
                                      item['id']))
        return events

    def _duty_coverage(self, start_us: int, end_us: int
                       ) -> dict[str, Any] | None:
        """Half-open clipped coverage of a pull window by Duty/Flight/Commute.

        Adjacent and overlapping spans are merged before union coverage is
        measured, so a multi-span union can reach 100% while partial overlap
        returns a coverage diagnostic. The target window is never truncated.
        """
        duty = self._non_personal_events()
        duration_us = end_us - start_us
        if not duty or duration_us <= 0:
            return None
        horizon_us = int(self.kernel.horizon_us)
        merged: list[tuple[int, int]] = []
        for event in duty:
            a = max(0, int(event['start_us']))
            b = min(horizon_us, int(event['end_us']))
            if b <= a:
                continue
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        overlap_us = 0
        for a, b in merged:
            overlap_us += max(0, min(end_us, b) - max(start_us, a))
        if overlap_us <= 0:
            return None
        covering = [event for event in duty
                    if max(start_us, int(event['start_us']))
                    < min(end_us, int(event['end_us']))]
        fraction = min(1.0, max(0.0, overlap_us / float(duration_us)))
        if overlap_us >= duration_us:
            return {
                'code': 'outside_personal_waking_domain',
                'message': (
                    'rejected without writing: the target pull window lies '
                    '100% outside the personal waking domain (covered by the '
                    'union of non-personal Duty/Flight/Commute spans); fixed '
                    'Commitments remain inside the personal waking domain'),
                'coverage_fraction': 1.0,
                'covered_us': overlap_us,
                'target_us': duration_us,
                'uncovered_us': 0,
                'hard_spans': covering,
                'overlapping_spans': covering,
            }
        return {
            'code': 'partial_non_personal_overlap',
            'message': (
                'accepted intact without truncation: '
                f'{fraction:.6f} of the target pull window overlaps '
                'non-personal Duty/Flight/Commute spans'),
            'coverage_fraction': fraction,
            'covered_us': overlap_us,
            'target_us': duration_us,
            'uncovered_us': duration_us - overlap_us,
            'hard_spans': covering,
            'overlapping_spans': covering,
            'truncated': False,
        }

    def modify_landscape(self, arguments: Mapping[str, Any] | None = None,
                         **kwargs: Any) -> dict[str, Any]:
        args = _merge_arguments(arguments, kwargs)
        action = args.get('action')
        if action not in ('upsert_pull', 'remove_pull', 'reset',
                          'set_baseline'):
            return {
                'ok': False,
                'tool': 'modify_landscape',
                'status': 'invalid_action',
                'error': (
                    "action must be one of 'upsert_pull', 'remove_pull', "
                    "'reset', 'set_baseline'"),
                'landscape': _serialize_landscape(self.landscape),
                'written': False,
            }
        before = self.landscape
        if action == 'upsert_pull':
            interval = _resolve_interval(
                self.kernel, args, default_timezone=self.timezone_name)
            assert interval is not None
            start_us = int(interval['start_us'])
            end_us = int(interval['end_us'])
            if start_us < 0 or end_us > self.kernel.horizon_us:
                return {
                    'ok': False,
                    'tool': 'modify_landscape',
                    'action': action,
                    'status': 'out_of_horizon',
                    'error': 'pull window lies outside the planning horizon',
                    'written': False,
                    'landscape': _serialize_landscape(self.landscape),
                }
            if end_us <= start_us:
                return {
                    'ok': False,
                    'tool': 'modify_landscape',
                    'action': action,
                    'status': 'invalid_window',
                    'error': 'pull window requires start before end',
                    'written': False,
                    'landscape': _serialize_landscape(self.landscape),
                }
            target_pct = args.get('target_pct')
            if target_pct is None:
                raise ValueError('upsert_pull requires target_pct')
            target = float(target_pct)
            if isinstance(target_pct, bool) or not math.isfinite(target) \
                    or not 0.0 <= target <= 200.0:
                raise ValueError('target_pct must be finite and in [0, 200]')
            slope_name = args.get('slope', args.get('tau_preset', 'medium'))
            tau_hours = args.get('tau_hours')
            if tau_hours is not None:
                if isinstance(tau_hours, bool) or not isinstance(
                        tau_hours, (int, float)) or not math.isfinite(
                        float(tau_hours)) or float(tau_hours) <= 0.0:
                    raise ValueError('tau_hours must be finite and > 0')
                tau_hours = float(tau_hours)
            else:
                if slope_name not in TAU_PRESETS:
                    raise ValueError(
                        "slope must be one of 'sharp', 'medium', 'gentle'")
                tau_hours = float(TAU_PRESETS[slope_name])
            pull_id = args.get('pull_id')
            if pull_id is None:
                existing = {pull.pull_id for pull in self.landscape.pulls}
                candidate_index = len(existing) + 1
                while f'pull-{candidate_index}' in existing:
                    candidate_index += 1
                pull_id = f'pull-{candidate_index}'
            if not isinstance(pull_id, str) or not pull_id.strip():
                raise ValueError('pull_id must be a non-empty string')
            coverage = self._duty_coverage(start_us, end_us)
            if coverage is not None \
                    and coverage['code'] == 'outside_personal_waking_domain':
                serialized = _serialize_landscape(self.landscape)
                return {
                    'ok': False,
                    'tool': 'modify_landscape',
                    'action': action,
                    'status': 'conflict',
                    'written': False,
                    'error': coverage['message'],
                    'conflict': coverage,
                    'conflict_diagnostic': coverage,
                    'landscape': serialized,
                    'landscape_unchanged': True,
                }
            evidence_id = args.get('evidence_id') or pull_id
            inferred = args.get('inferred', False)
            if not isinstance(inferred, bool):
                raise ValueError('inferred must be a boolean')
            pull = SmoothPull(
                start_us=start_us,
                end_us=end_us,
                tau_us=int(round(tau_hours * _US_PER_HOUR)),
                target_pct=target,
                evidence_id=str(evidence_id),
                pull_id=pull_id,
                inferred=inferred,
            )
            new_landscape = upsert_pull(self.landscape, pull)
            validate_landscape(new_landscape, self.geometry)
            replaced = any(item.pull_id == pull_id for item in before.pulls)
            self.landscape = new_landscape
            pull_payload = _serialize_pull(pull)
            pull_payload.update({
                'start_utc': interval['start_utc'],
                'end_utc': interval['end_utc'],
            })
            response = {
                'ok': True,
                'tool': 'modify_landscape',
                'action': action,
                'status': 'updated' if replaced else 'created',
                'written': True,
                'replaced': replaced,
                'pull': pull_payload,
                'landscape': _serialize_landscape(self.landscape),
                'landscape_changed': True,
            }
            if coverage is not None:
                response['partial_coverage'] = coverage
                response['partial_coverage_diagnostic'] = coverage
                response['coverage_diagnostic'] = coverage
            return response
        if action == 'remove_pull':
            pull_id = args.get('pull_id')
            if not isinstance(pull_id, str) or not pull_id.strip():
                raise ValueError('remove_pull requires a non-empty pull_id')
            try:
                new_landscape = remove_pull(self.landscape, pull_id)
            except ValueError as exc:
                return {
                    'ok': False,
                    'tool': 'modify_landscape',
                    'action': action,
                    'status': 'not_found',
                    'written': False,
                    'error': str(exc),
                    'landscape': _serialize_landscape(self.landscape),
                    'landscape_unchanged': True,
                }
            validate_landscape(new_landscape, self.geometry)
            self.landscape = new_landscape
            return {
                'ok': True,
                'tool': 'modify_landscape',
                'action': action,
                'status': 'removed',
                'written': True,
                'removed_pull_id': pull_id,
                'landscape': _serialize_landscape(self.landscape),
                'landscape_changed': True,
            }
        if action == 'reset':
            baseline_mode = args.get('baseline_mode')
            new_landscape = reset_landscape(
                self.landscape, baseline_mode=baseline_mode)
            validate_landscape(new_landscape, self.geometry)
            self.landscape = new_landscape
            return {
                'ok': True,
                'tool': 'modify_landscape',
                'action': action,
                'status': 'reset',
                'written': True,
                'removed_pull_count': len(before.pulls),
                'landscape': _serialize_landscape(self.landscape),
                'landscape_changed': True,
            }
        # set_baseline
        updates: dict[str, Any] = {}
        if 'baseline_mode' in args:
            baseline_mode = args.get('baseline_mode')
            if baseline_mode not in ('local_daytime', 'home_daytime'):
                raise ValueError(
                    "baseline_mode must be 'local_daytime' or 'home_daytime'")
            updates['baseline_mode'] = baseline_mode
        if 'edge_tau_hours' in args:
            edge_tau = args.get('edge_tau_hours')
            if isinstance(edge_tau, bool) or not isinstance(
                    edge_tau, (int, float)) or not math.isfinite(
                    float(edge_tau)) or float(edge_tau) <= 0.0:
                raise ValueError('edge_tau_hours must be finite and > 0')
            updates['edge_tau_hours'] = float(edge_tau)
        if not updates:
            raise ValueError(
                'set_baseline requires baseline_mode and/or edge_tau_hours')
        from dataclasses import replace as _replace
        new_landscape = _replace(self.landscape, **updates)
        validate_landscape(new_landscape, self.geometry)
        self.landscape = new_landscape
        return {
            'ok': True,
            'tool': 'modify_landscape',
            'action': action,
            'status': 'baseline_updated',
            'written': True,
            'landscape': _serialize_landscape(self.landscape),
            'landscape_changed': self.landscape != before,
        }

    # ------------------------------------------------------------------
    # modify_sleep
    # ------------------------------------------------------------------
    def _block_interval(self, block: Mapping[str, Any],
                        default_timezone: str) -> tuple[datetime, datetime]:
        tz_name = str(block.get('timezone') or default_timezone)
        if 'start_utc' in block or 'end_utc' in block:
            start = _parse_datetime_value(block.get('start_utc'),
                                          timezone_name=None)
            end = _parse_datetime_value(block.get('end_utc'), timezone_name=None)
        elif 'start_local' in block or 'end_local' in block:
            start = _parse_local_value(block.get('start_local'), tz_name,
                                       self.kernel.t0)
            end = _parse_local_value(block.get('end_local'), tz_name,
                                     self.kernel.t0)
        elif 'start_us' in block or 'end_us' in block:
            start_us = block.get('start_us')
            end_us = block.get('end_us')
            if isinstance(start_us, bool) or not isinstance(start_us, int) \
                    or isinstance(end_us, bool) or not isinstance(end_us, int):
                raise ValueError('block start_us/end_us must be integers')
            start = self.kernel.t0 + timedelta(microseconds=int(start_us))
            end = self.kernel.t0 + timedelta(microseconds=int(end_us))
        elif 'start' in block or 'end' in block:
            start = _parse_datetime_value(block.get('start'),
                                          timezone_name=None)
            end = _parse_datetime_value(block.get('end'), timezone_name=None)
        else:
            raise ValueError(
                'block requires start_utc/end_utc, start_local/end_local, '
                'start_us/end_us or start/end')
        return start.astimezone(timezone.utc), end.astimezone(timezone.utc)

    def _set_sleep_blocks(self, *, blocks: Sequence[Mapping[str, Any]],
                          arguments: Mapping[str, Any], seed_id: str
                          ) -> dict[str, Any]:
        if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes)):
            raise ValueError('blocks must be a list of block mappings')
        if not blocks:
            raise ValueError('blocks must not be empty')
        default_timezone = str(
            arguments.get('timezone') or self.timezone_name)
        converted: list[dict[str, Any]] = []
        for index, block in enumerate(blocks):
            if not isinstance(block, Mapping):
                raise ValueError(f'blocks[{index}] must be a mapping')
            start, end = self._block_interval(block, default_timezone)
            if end <= start:
                raise ValueError(f'blocks[{index}] requires start < end')
            converted.append({
                'start_utc': stamp(start),
                'end_utc': stamp(end),
                'role': block.get('role', 'main'),
            })
        converted.sort(key=lambda item: (item['start_utc'], item['end_utc']))
        pinned_raw = arguments.get(
            'pinned',
            arguments.get('pinned_block_indices',
                          arguments.get('pinned_indices')))
        if pinned_raw is None and self.sleep_draft is not None \
                and len(self.sleep_draft.blocks) == len(converted):
            pinned = self.sleep_draft.pinned_block_indices
        elif pinned_raw is None:
            pinned = ()
        else:
            if not isinstance(pinned_raw, Sequence) \
                    or isinstance(pinned_raw, (str, bytes)):
                raise ValueError('pinned must be a list of block indices')
            pinned = tuple(int(index) for index in pinned_raw)
        authority_block = arguments.get('authority')
        if authority_block is not None and not isinstance(
                authority_block, Mapping):
            raise ValueError('authority must be a mapping')

        def authority_flag(name: str, default: bool) -> bool:
            if name in arguments:
                value = arguments[name]
            elif authority_block is not None and name in authority_block:
                value = authority_block[name]
            elif self.sleep_draft is not None:
                return bool(getattr(self.sleep_draft, name))
            else:
                return default
            if not isinstance(value, bool):
                raise ValueError(f'{name} must be a boolean')
            return value

        source = arguments.get(
            'source',
            self.sleep_draft.source if self.sleep_draft is not None
            else 'model_draft')
        if source not in ('model_draft', 'user_accepted'):
            raise ValueError(
                "source must be 'model_draft' or 'user_accepted'")
        min_continuous = arguments.get(
            'min_continuous_main_minutes',
            (self.sleep_draft.min_continuous_main_minutes
             if self.sleep_draft is not None else None))
        seed = WarmStartSeed(
            seed_id=str(arguments.get('seed_id') or seed_id),
            source=source,
            snapshot_id=self.snapshot_id,
            blocks=warm_blocks_from_dicts(converted),
            pinned_block_indices=tuple(sorted(set(pinned))),
            allow_shift=authority_flag('allow_shift', True),
            allow_resize=authority_flag('allow_resize', True),
            allow_split=authority_flag('allow_split', False),
            allow_delete=authority_flag('allow_delete', False),
            allow_role_change=authority_flag('allow_role_change', False),
            min_continuous_main_minutes=min_continuous,
        )
        before_landscape = self.landscape
        self.sleep_draft = seed
        if self.landscape != before_landscape:  # pragma: no cover - invariant
            raise RuntimeError('modify_sleep must never modify the landscape')
        return {
            'ok': True,
            'tool': 'modify_sleep',
            'status': 'sleep_draft_updated',
            'optimization_seed_only': True,
            'landscape_modified': False,
            'landscape_unchanged': True,
            'seed': _serialize_seed(seed),
            'blocks': _serialize_seed(seed)['blocks'],
            'pinned_block_indices': list(seed.pinned_block_indices),
            'authority': dict(seed.authority),
            'landscape': _serialize_landscape(self.landscape),
        }

    def modify_sleep(self, arguments: Mapping[str, Any] | None = None,
                     **kwargs: Any) -> dict[str, Any]:
        args = _merge_arguments(arguments, kwargs)
        blocks = args.get('blocks', args.get('sleep_blocks'))
        if blocks is None:
            return {
                'ok': False,
                'tool': 'modify_sleep',
                'status': 'invalid_arguments',
                'error': 'modify_sleep requires a blocks list',
                'landscape_modified': False,
                'landscape_unchanged': True,
                'landscape': _serialize_landscape(self.landscape),
            }
        try:
            return self._set_sleep_blocks(
                blocks=list(blocks),
                arguments=args,
                seed_id=f'sleep-draft-{self._turn + 1}',
            )
        except (ValueError, TypeError) as exc:
            return {
                'ok': False,
                'tool': 'modify_sleep',
                'status': 'invalid_arguments',
                'error': str(exc),
                'optimization_seed_only': True,
                'landscape_modified': False,
                'landscape_unchanged': True,
                'landscape': _serialize_landscape(self.landscape),
            }

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------
    def _warm_config(self, max_evaluations: int,
                     max_proposals_per_parent: int) -> EventSearchConfig:
        total = int(max_evaluations)
        repair_reserve = min(total, max(1, total // 4))
        remaining = total - repair_reserve
        hot_reserve = min(remaining,
                          max(1 if remaining > 0 else 0, remaining // 2))
        cold_reserve = total - repair_reserve - hot_reserve
        return EventSearchConfig(
            max_evaluations=total,
            window_anchored_seeds=True,
            window_reanchor_moves=True,
            clip_to_spontaneous=True,
            max_proposals_per_parent=int(max_proposals_per_parent),
            repair_reserved_evaluations=repair_reserve,
            hot_neighborhood_reserved_evaluations=hot_reserve,
            cold_reserved_evaluations=cold_reserve,
            max_warm_seeds=1,
            max_invalid_repair_proposals=64,
        )

    @staticmethod
    def _candidate_seed(kernel: FastKernel, blocks: Sequence[Mapping[str, Any]],
                        *, seed_id: str, snapshot_id: str,
                        pinned_block_indices: Sequence[int] = ()
                        ) -> WarmStartSeed:
        return WarmStartSeed(
            seed_id=seed_id,
            source='model_draft',
            snapshot_id=snapshot_id,
            blocks=warm_blocks_from_dicts([dict(block) for block in blocks]),
            pinned_block_indices=tuple(pinned_block_indices),
            allow_shift=True,
            allow_resize=True,
            allow_split=False,
            allow_delete=False,
            allow_role_change=False,
        )

    def search(self, arguments: Mapping[str, Any] | None = None,
               **kwargs: Any) -> dict[str, Any]:
        args = _merge_arguments(arguments, kwargs)
        allowed = {
            'cold_start', 'max_evaluations',
            'max_proposals_per_parent', 'refine_evaluations',
        }
        unknown = sorted(set(args) - allowed)
        if unknown:
            raise ValueError(f'unknown search arguments: {unknown}')
        cold_start = args.get('cold_start', False)
        if not isinstance(cold_start, bool):
            raise ValueError('cold_start must be a boolean')
        max_evaluations = args.get('max_evaluations',
                                   _DEFAULT_MAX_EVALUATIONS)
        if isinstance(max_evaluations, bool) or not isinstance(
                max_evaluations, int) or max_evaluations < 1:
            raise ValueError('max_evaluations must be a positive integer')
        max_proposals = args.get('max_proposals_per_parent', 20)
        if isinstance(max_proposals, bool) or not isinstance(
                max_proposals, int) or max_proposals < 0:
            raise ValueError('max_proposals_per_parent must be >= 0')
        refine_evaluations = args.get('refine_evaluations', 30)
        if isinstance(refine_evaluations, bool) or not isinstance(
                refine_evaluations, int) or refine_evaluations < 1:
            raise ValueError('refine_evaluations must be a positive integer')

        seed = self.sleep_draft
        use_warm = seed is not None and not cold_start
        mode = 'warm' if use_warm else 'cold'
        polish_info: dict[str, Any] | None = None
        landscape = self.landscape
        if use_warm:
            assert seed is not None
            config = self._warm_config(max_evaluations, max_proposals)
            result = run_event_search(
                self.kernel, config=config, warm_seeds=[seed],
                landscape=landscape)
        else:
            config = EventSearchConfig(
                max_evaluations=int(max_evaluations),
                window_anchored_seeds=True,
                window_reanchor_moves=True,
                clip_to_spontaneous=True,
                max_proposals_per_parent=int(max_proposals),
            )
            result = run_event_search(
                self.kernel, config=config, landscape=landscape)

        candidates_by_plan: dict[tuple[tuple[int, int], ...], EventCandidate] = {
            candidate.plan: candidate for candidate in result.valid_pool
        }

        def ensure_intent(candidate: EventCandidate) -> float:
            if candidate.intent_waking_hours is not None:
                return float(candidate.intent_waking_hours)
            fresh = self.kernel.evaluate(
                [dict(block) for block in candidate.blocks])
            intent = intent_objective_for_evaluation(
                fresh, landscape, self.geometry)
            return float(intent[0])

        if use_warm and seed is not None and seed.pinned_block_indices:
            seed_plan = tuple(sorted(
                (
                    _relative_us(dt(block.start_utc), self.kernel.t0),
                    _relative_us(dt(block.end_utc), self.kernel.t0),
                )
                for block in seed.blocks))
            for plan in list(candidates_by_plan):
                if any(index >= len(plan) or plan[index] != seed_plan[index]
                       for index in seed.pinned_block_indices):
                    del candidates_by_plan[plan]

        if use_warm and candidates_by_plan:
            pool_list = sorted(candidates_by_plan.values(),
                               key=lambda candidate: candidate.plan)
            intent_vector = lambda candidate: candidate.intent_objective
            polished_seed = _pick_balanced(
                _frontier_items(pool_list, intent_vector), intent_vector)
            if polished_seed is not None:
                refine = continuous_cooperative_refine(
                    self.kernel, polished_seed.plan, landscape=landscape,
                    config=CooperativeRefinementConfig(
                        max_evaluations=int(refine_evaluations)),
                    pinned_block_indices=(
                        seed.pinned_block_indices if seed is not None else ()),
                )
                polish_info = {
                    'status': refine.status,
                    'evaluations': refine.evaluations,
                    'improved': refine.improved,
                    'cliff_rejections': refine.cliff_rejections,
                    'eq17_clips': refine.eq17_clips,
                    'initial_plan': [list(span) for span in refine.initial_plan],
                    'best_plan': (None if refine.best_plan is None
                                  else [list(span) for span in refine.best_plan]),
                }
                if (refine.best_plan is not None
                        and refine.best_blocks is not None
                        and refine.best_metrics is not None):
                    fresh = self.kernel.evaluate(
                        [dict(block) for block in refine.best_blocks])
                    if fresh.gate_passed:
                        intent = intent_objective_for_evaluation(
                            fresh, landscape, self.geometry)
                        metrics = refine.best_metrics
                        if not isinstance(metrics, EventSearchMetrics):
                            metrics = _metrics_from_evaluation(fresh)
                        polished = EventCandidate(
                            plan=tuple(sorted(refine.best_plan)),
                            blocks=tuple(dict(block)
                                         for block in refine.best_blocks),
                            metrics=metrics,
                            source='continuous_polish',
                            intent_waking_hours=float(intent[0]),
                        )
                        candidates_by_plan[polished.plan] = polished

        candidates = sorted(candidates_by_plan.values(),
                            key=lambda candidate: candidate.plan)
        intent_hours = {candidate.plan: ensure_intent(candidate)
                        for candidate in candidates}
        raw_vector = lambda candidate: (
            float(candidate.metrics.w_eff),
            -float(candidate.metrics.exceedance_hours),
            float(candidate.metrics.reserve_score_end),
        )
        intent_vector = lambda candidate: (
            float(intent_hours[candidate.plan]),
            -float(candidate.metrics.exceedance_hours),
            float(candidate.metrics.reserve_score_end),
        )
        raw_frontier = _frontier_items(candidates, raw_vector)
        intent_frontier = _frontier_items(candidates, intent_vector)
        intent_pool = intent_frontier or candidates

        labels_by_plan: dict[tuple[tuple[int, int], ...], list[str]] = defaultdict(list)
        selected: dict[str, EventCandidate | None] = {
            'balanced': _pick_balanced(intent_pool, intent_vector),
            'more_daytime': _extreme_pick(
                intent_pool, intent_vector, (0, 1, 2)),
            'less_fatigue': _extreme_pick(
                intent_pool, intent_vector, (1, 0, 2)),
            'reserve_first': _extreme_pick(
                intent_pool, intent_vector, (2, 1, 0)),
        }
        for label in ('balanced', 'more_daytime', 'less_fatigue',
                      'reserve_first'):
            candidate = selected[label]
            if candidate is not None and label not in labels_by_plan[candidate.plan]:
                labels_by_plan[candidate.plan].append(label)

        def payload(candidate: EventCandidate | None) -> dict[str, Any] | None:
            if candidate is None:
                return None
            result_payload: dict[str, Any] = {
                'plan': [list(span) for span in candidate.plan],
                'signature': [list(span) for span in candidate.plan],
                'blocks': [dict(block) for block in candidate.blocks],
                'source': candidate.source,
                'labels': list(labels_by_plan.get(candidate.plan, [])),
            }
            result_payload.update(_payload_metrics(
                candidate, intent_hours[candidate.plan]))
            return result_payload

        main_candidate = selected['balanced']
        main_payload = payload(main_candidate)
        lifestyle_picks = {
            label: payload(selected[label])
            for label in ('more_daytime', 'less_fatigue', 'reserve_first')
        }
        alternatives: list[dict[str, Any]] = []
        seen_alternative_plans: set[tuple[tuple[int, int], ...]] = set()
        for label in ('more_daytime', 'less_fatigue', 'reserve_first',
                      'balanced'):
            candidate = selected[label]
            if candidate is None:
                continue
            if main_candidate is not None \
                    and candidate.plan == main_candidate.plan:
                continue
            if candidate.plan in seen_alternative_plans:
                continue
            seen_alternative_plans.add(candidate.plan)
            alternatives.append(payload(candidate))

        # The current arrangement for the next turn becomes the returned main
        # plan (so a following default search warm-starts from it).
        if main_candidate is not None:
            preserved_pins: tuple[int, ...] = ()
            if seed is not None and len(seed.blocks) == len(main_candidate.plan):
                preserved_pins = seed.pinned_block_indices
            try:
                self.sleep_draft = self._candidate_seed(
                    self.kernel, main_candidate.blocks,
                    seed_id=f'search-result-{self._turn + 1}',
                    snapshot_id=self.snapshot_id,
                    pinned_block_indices=preserved_pins)
            except ValueError:
                pass
        self.last_search_result = result
        self._turn += 1
        return {
            'ok': True,
            'tool': 'search',
            'mode': mode,
            'warm_started': mode == 'warm',
            'cold_start': mode == 'cold',
            'cold_start_requested': bool(cold_start),
            'main': main_payload,
            'recommendation': main_payload,
            'alternatives': alternatives,
            'deduplicated_alternatives': alternatives,
            'lifestyle_picks': lifestyle_picks,
            'policy_picks': {
                'balanced': main_payload,
                'more_daytime': lifestyle_picks['more_daytime'],
                'less_fatigue': lifestyle_picks['less_fatigue'],
                'reserve_first': lifestyle_picks['reserve_first'],
            },
            'intent_frontier_size': len(intent_frontier),
            'raw_frontier_size': len(raw_frontier),
            'valid_pool_size': len(candidates),
            'evaluations': result.evaluations,
            'gate_passing_evaluations': result.gate_passing_evaluations,
            'failed_evaluations': result.failed_evaluations,
            'max_evaluations': result.max_evaluations,
            'landscape_guided': result.landscape_guided,
            'landscape': _serialize_landscape(self.landscape),
            'search_info': {
                'landscape_guided': result.landscape_guided,
                'evaluations': result.evaluations,
                'gate_passing_evaluations': result.gate_passing_evaluations,
                'max_evaluations': result.max_evaluations,
                'seed_count': result.seed_count,
                'warm_start_results': len(result.warm_start_results),
                'valid_pool_size': len(result.valid_pool),
            },
            'polish': polish_info,
            'sleep_draft': (None if self.sleep_draft is None
                            else _serialize_seed(self.sleep_draft)),
        }


SchedulingToolbox = PlannerToolSession
PlannerToolbox = PlannerToolSession
ToolSession = PlannerToolSession
PlannerTools = PlannerToolSession
TOOL_EXECUTORS = {
    name: getattr(PlannerToolSession, name) for name in TOOL_NAMES
}


def execute_tool(session: PlannerToolSession, tool_name: str,
                 arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Execute one named tool against ``session`` and return a JSON-ready dict."""
    if not isinstance(session, PlannerToolSession):
        raise TypeError('session must be a PlannerToolSession')
    return session.execute(tool_name, arguments)


def run_tool(session: PlannerToolSession, tool_name: str,
             arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return execute_tool(session, tool_name, arguments)


dispatch_tool = run_tool


# Module-level pure executor entry points delegating to a session.
def observe(session: PlannerToolSession,
            arguments: Mapping[str, Any] | None = None,
            **kwargs: Any) -> dict[str, Any]:
    return session.observe(arguments, **kwargs)


def inspect_landscape(session: PlannerToolSession,
                      arguments: Mapping[str, Any] | None = None,
                      **kwargs: Any) -> dict[str, Any]:
    return session.inspect_landscape(arguments, **kwargs)


def modify_landscape(session: PlannerToolSession,
                     arguments: Mapping[str, Any] | None = None,
                     **kwargs: Any) -> dict[str, Any]:
    return session.modify_landscape(arguments, **kwargs)


def modify_sleep(session: PlannerToolSession,
                 arguments: Mapping[str, Any] | None = None,
                 **kwargs: Any) -> dict[str, Any]:
    return session.modify_sleep(arguments, **kwargs)


def search(session: PlannerToolSession,
           arguments: Mapping[str, Any] | None = None,
           **kwargs: Any) -> dict[str, Any]:
    return session.search(arguments, **kwargs)


tool_observe = observe
tool_inspect_landscape = inspect_landscape
tool_modify_landscape = modify_landscape
tool_modify_sleep = modify_sleep
tool_search = search
