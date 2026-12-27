"""Deterministic planner tool executors and OpenAI-compatible JSON schemas.

This module is the pure deterministic tool layer for the MVP scheduling agent
and the ``understanding`` / ``landscape`` evaluation sandboxes.  It exposes
exactly six tools:

- ``observe``: five-block structured summary of the current timeline, sleep
  plan/gate, objective metrics, severe-fatigue periods and Waking Landscape;
- ``inspect_landscape``: 15-minute local-window terrain sampling;
- ``modify_commitment``: create / update / delete user-visible Commitments
  (``fixed`` or ``flexible``) with automatic linked peaks (fixed
  ``tau = 0.5h``) and deterministic conflict validation in the shared session
  draft;
- ``modify_landscape``: named reversible pull CRUD plus baseline changes with
  outside-personal-waking-domain conflict rejection (independent pulls only;
  commitment-linked peaks belong to their commitment lifecycle);
- ``modify_sleep``: set/update the sleep draft seed (optimization initial
  value only; never changes the landscape) with stable pinned block identity;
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
from dataclasses import dataclass, replace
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
from .intrusion import (
    ALLOWED_INTRUSION_STATUSES,
    project_flexible_commitments,
)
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
    'DEFAULT_COMMITMENT_TAU_HOURS',
    'DEFAULT_COMMITMENT_TARGET_PCT',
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
    'modify_commitment',
    'modify_landscape',
    'modify_sleep',
    'search',
    'tool_observe',
    'tool_inspect_landscape',
    'tool_modify_commitment',
    'tool_modify_landscape',
    'tool_modify_sleep',
    'tool_search',
]

TOOL_NAMES = (
    'observe',
    'inspect_landscape',
    'modify_commitment',
    'modify_landscape',
    'modify_sleep',
    'search',
)

_US_PER_MINUTE = 60_000_000
_US_PER_HOUR = 3_600_000_000
_DEFAULT_MAX_EVALUATIONS = 240
_DEFAULT_STEP_MINUTES = 15.0
#: Locked MVP fixed tau for every commitment-linked SmoothPull peak.
DEFAULT_COMMITMENT_TAU_HOURS = 0.5
#: Neutral default absolute target height when create omits ``target_pct``.
DEFAULT_COMMITMENT_TARGET_PCT = 150.0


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
            'name': 'modify_commitment',
            'description': (
                'Create, update or delete a user-visible Commitment in the '
                'shared session draft. timing=fixed makes it a Physical '
                'Feasibility Gate hard boundary; timing=flexible keeps it '
                'negotiable. Both timings automatically maintain one linked '
                'SmoothPull peak at the fixed tau=0.5h with absolute '
                'target_pct in [0, 200] (no slope or alertness parameter). '
                'UTC half-open [start, end) conflict checks are deterministic '
                'and rejections are atomic with zero mutation. A fixed '
                'Commitment conflicting with an unpinned sleep draft flags '
                'needs_repair; conflict with a Pinned Sleep Block is flagged '
                'and never silently moved or dropped by search.'),
            'parameters': {
                'type': 'object',
                'properties': {
                    'action': {
                        'type': 'string',
                        'enum': ['create', 'update', 'delete'],
                    },
                    'commitment_id': {'type': 'string'},
                    'id': {'type': 'string'},
                    'title': {'type': 'string'},
                    'timing': {
                        'type': 'string',
                        'enum': ['fixed', 'flexible'],
                    },
                    'target_pct': {
                        'type': 'number',
                        'minimum': 0,
                        'maximum': 200,
                    },
                    'timezone': {'type': 'string'},
                    'start_local': {'type': 'string'},
                    'end_local': {'type': 'string'},
                    'start_utc': {'type': 'string'},
                    'end_utc': {'type': 'string'},
                    'start': {'type': 'string'},
                    'end': {'type': 'string'},
                    'start_us': {'type': 'integer'},
                    'end_us': {'type': 'integer'},
                },
                'required': ['action'],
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
                'independent SmoothPull, reset independent pulls, or set '
                'baseline parameters. A pull whose target window is 100% '
                'covered by the union of Duty/Flight/Commute spans is '
                'rejected with an explicit outside_personal_waking_domain '
                'conflict diagnostic. Fixed Commitments stay inside the '
                'personal waking domain and accept peak/valley pulls; '
                'partial Duty/Flight/Commute overlap is written intact with '
                'a coverage diagnostic. Commitment-linked pulls are owned by '
                'modify_commitment and are preserved by reset.'),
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
                'Set or update the sleep draft seed with stable block '
                'identities (block_id) and optional pins via pinned_block_ids '
                'or legacy pinned / pinned_block_indices. The draft is an '
                'optimization warm-start initial value only and never '
                'modifies the Waking Landscape.'),
            'parameters': {
                'type': 'object',
                'properties': {
                    'blocks': {
                        'type': 'array',
                        'items': {
                            'type': 'object',
                            'properties': {
                                'block_id': {'type': 'string'},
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
                    'pinned_block_ids': {
                        'type': 'array',
                        'items': {'type': 'string'},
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
        'linked_commitment_id': pull.linked_commitment_id,
        'ownership': ('commitment-linked'
                      if pull.linked_commitment_id is not None
                      else 'independent'),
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
    pinned_indices = set(seed.pinned_block_indices)
    pinned_ids = set(seed.pinned_block_ids)
    return {
        'seed_id': seed.seed_id,
        'source': seed.source,
        'snapshot_id': seed.snapshot_id,
        'blocks': [
            {
                'block_id': block.block_id,
                'start_utc': block.start_utc,
                'end_utc': block.end_utc,
                'role': block.role,
                'pinned': (index in pinned_indices
                           or (block.block_id is not None
                               and block.block_id in pinned_ids)),
            }
            for index, block in enumerate(seed.blocks)
        ],
        'pinned_block_indices': list(seed.pinned_block_indices),
        'pinned_block_ids': list(seed.pinned_block_ids),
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
    """Deterministic stateful session for the six planner tools.

    The session owns the immutable base timeline snapshot, the shared session
    draft (Commitments, Waking Landscape and sleep draft), and the current
    physiology kernel/geometry.  No tool mutates the caller's input snapshot
    and no tool calls an LLM, random source or the passive instinctive
    simulator.  Every Commitment mutation runs through one atomic internal
    draft transaction that rebuilds the kernel and refreshes derived state.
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
        self._base_snapshot = deepcopy(dict(timeline_snapshot))
        self._physiology_config = physiology_config
        self._enable_sleep_inertia = enable_sleep_inertia
        # Public attribute remains an immutable copy of the caller's input.
        self.timeline_snapshot = deepcopy(self._base_snapshot)
        self._effective_snapshot = deepcopy(self._base_snapshot)
        if reference_time_utc is None:
            reference_time_utc = (
                self.timeline_snapshot.get('now_utc')
                or self.timeline_snapshot.get('reference_time_utc'))
        if reference_time_utc is None:
            raise ValueError('reference_time_utc is required')
        horizon = (float(horizon_hours) if horizon_hours is not None
                   else self._infer_horizon_hours(self._base_snapshot,
                                                  reference_time_utc))
        self.kernel = FastKernel(
            deepcopy(self._effective_snapshot),
            reference_time_utc=stamp(reference_time_utc),
            horizon_hours=horizon,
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
        self._base_snapshot_id = snapshot_id
        self._draft_revision = 0
        self._block_id_counter = 0
        self._commitments: dict[str, dict[str, Any]] = {}
        self._load_commitments(self._base_snapshot)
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
            self.sleep_draft = self._normalize_seed_ids(
                sleep_draft, snapshot_id=self.snapshot_id)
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

    @property
    def draft_revision(self) -> int:
        return self._draft_revision

    @property
    def revision(self) -> int:
        return self._draft_revision

    # ------------------------------------------------------------------
    # Shared session draft internals (commitments, links, atomic refresh)
    # ------------------------------------------------------------------
    def _base_event_ids(self) -> set[str]:
        ids: set[str] = set()
        for raw in self._base_snapshot.get('events') or ():
            if isinstance(raw, Mapping) and isinstance(raw.get('id'), str):
                ids.add(raw['id'])
        return ids

    def _next_commitment_id(self) -> str:
        used = self._base_event_ids() | set(self._commitments)
        index = len(self._commitments) + 1
        while f'commitment-{index}' in used:
            index += 1
        return f'commitment-{index}'

    def _new_block_id(self, used: set[str]) -> str:
        while True:
            self._block_id_counter += 1
            candidate = f'sleep-block-{self._block_id_counter}'
            if candidate not in used:
                used.add(candidate)
                return candidate

    @staticmethod
    def _linked_pull_id(commitment_id: str) -> str:
        return f'commitment:{commitment_id}:peak'

    @staticmethod
    def _parse_commitment_interval(raw: Mapping[str, Any]
                                   ) -> tuple[str, str]:
        start = _parse_datetime_value(raw.get('start_utc'), timezone_name=None)
        end = _parse_datetime_value(raw.get('end_utc'), timezone_name=None)
        if end <= start:
            raise ValueError('commitment requires start_utc < end_utc')
        return stamp(start.astimezone(timezone.utc)), stamp(
            end.astimezone(timezone.utc))

    def _load_commitments(self, snapshot: Mapping[str, Any]) -> None:
        reserved = {
            'id', 'kind', 'locked', 'start_utc', 'end_utc', 'title',
            'target_pct', 'timing', 'linked_pull_id', 'linked_commitment_id',
        }
        pending: list[dict[str, Any]] = []
        for raw in snapshot.get('events') or ():
            if not isinstance(raw, Mapping):
                continue
            if str(raw.get('kind', '')) != 'commitment':
                continue
            record: dict[str, Any] = {}
            cid = raw.get('id')
            if not isinstance(cid, str) or not cid.strip():
                cid = None
            record['id'] = cid
            record['start_utc'], record['end_utc'] = \
                self._parse_commitment_interval(raw)
            record['timing'] = ('fixed' if bool(raw.get('locked', True))
                                else 'flexible')
            title = raw.get('title', raw.get('label', raw.get('name', '')))
            record['title'] = (str(title).strip()
                               if isinstance(title, str) else '')
            target_raw = raw.get('target_pct')
            if target_raw is not None:
                if isinstance(target_raw, bool) or not isinstance(
                        target_raw, (int, float)) or not math.isfinite(
                            float(target_raw)) or not 0.0 <= float(
                                target_raw) <= 200.0:
                    raise ValueError('commitment target_pct must be in [0, 200]')
                record['target_pct'] = float(target_raw)
            else:
                record['target_pct'] = None
            record['metadata'] = {
                key: deepcopy(value) for key, value in raw.items()
                if key not in reserved
            }
            pending.append(record)
        pending.sort(key=lambda item: (item['start_utc'], item['end_utc']))
        for record in pending:
            cid = record['id']
            if cid is None or cid in self._commitments:
                cid = self._next_commitment_id()
            record['id'] = cid
            self._commitments[cid] = record

    def _synthesize_event(self, record: Mapping[str, Any]) -> dict[str, Any]:
        event = deepcopy(dict(record.get('metadata') or {}))
        event.update({
            'id': record['id'],
            'kind': 'commitment',
            'locked': record['timing'] == 'fixed',
            'start_utc': record['start_utc'],
            'end_utc': record['end_utc'],
            'timezone': str(event.get('timezone') or self.timezone_name),
        })
        if record.get('title'):
            event['title'] = record['title']
        if record.get('target_pct') is not None:
            event['target_pct'] = float(record['target_pct'])
        event.pop('linked_pull_id', None)
        event.pop('linked_commitment_id', None)
        return event

    def _synthesize_snapshot(self, commitments: Mapping[str, Mapping[str, Any]],
                             *, snapshot_id: str) -> dict[str, Any]:
        snapshot = deepcopy(self._base_snapshot)
        base_events = [
            deepcopy(dict(raw)) for raw in
            (self._base_snapshot.get('events') or ())
            if isinstance(raw, Mapping)
            and str(raw.get('kind', '')) != 'commitment'
        ]
        commitment_events = [
            self._synthesize_event(record) for record in commitments.values()
        ]
        snapshot['events'] = base_events + commitment_events
        snapshot['snapshot_id'] = snapshot_id
        return snapshot

    def _serialize_commitment(self, record: Mapping[str, Any],
                              kernel: FastKernel | None = None
                              ) -> dict[str, Any]:
        active_kernel = kernel or self.kernel
        start = dt(record['start_utc'])
        end = dt(record['end_utc'])
        cid = record['id']
        linked_id = self._linked_pull_id(cid)
        linked = next(
            (pull for pull in self.landscape.pulls
             if pull.linked_commitment_id == cid or pull.pull_id == linked_id),
            None)
        payload = {
            'id': cid,
            'commitment_id': cid,
            'title': record.get('title', ''),
            'kind': 'commitment',
            'timing': record['timing'],
            'locked': record['timing'] == 'fixed',
            'start_utc': record['start_utc'],
            'end_utc': record['end_utc'],
            'start_us': _relative_us(start, active_kernel.t0),
            'end_us': _relative_us(end, active_kernel.t0),
            'duration_minutes': (end - start).total_seconds() / 60.0,
            'target_pct': (None if record.get('target_pct') is None
                           else float(record['target_pct'])),
            'timezone': str(record.get('metadata', {}).get(
                'timezone', self.timezone_name)),
            'linked_pull_id': (linked.pull_id if linked is not None
                               else (linked_id if record.get('target_pct')
                                     is not None else None)),
            'linked_peak_present': linked is not None,
        }
        for key, value in (record.get('metadata') or {}).items():
            if key not in payload and key not in ('label', 'title'):
                payload[key] = deepcopy(value)
        return payload

    def _linked_pull_for(self, commitment_id: str) -> SmoothPull | None:
        pull_id = self._linked_pull_id(commitment_id)
        for pull in self.landscape.pulls:
            if pull.linked_commitment_id == commitment_id \
                    or pull.pull_id == pull_id:
                return pull
        return None

    def _make_linked_pull(self, record: Mapping[str, Any], *,
                          start_us: int, end_us: int) -> SmoothPull:
        cid = record['id']
        target = record.get('target_pct')
        if target is None:
            target = DEFAULT_COMMITMENT_TARGET_PCT
            record['target_pct'] = float(target)
        return SmoothPull(
            start_us=int(start_us),
            end_us=int(end_us),
            tau_us=int(round(DEFAULT_COMMITMENT_TAU_HOURS * _US_PER_HOUR)),
            target_pct=float(target),
            evidence_id=f'commitment:{cid}',
            pull_id=self._linked_pull_id(cid),
            inferred=False,
            linked_commitment_id=cid,
        )

    def _normalize_seed_ids(self, seed: WarmStartSeed, *,
                            snapshot_id: str) -> WarmStartSeed:
        used: set[str] = {
            block.block_id for block in seed.blocks
            if block.block_id is not None
        }
        blocks: list[Any] = []
        for block in seed.blocks:
            block_id = block.block_id
            if block_id is None:
                block_id = self._new_block_id(used)
            blocks.append(replace(block, block_id=block_id))
        pinned_ids = tuple(
            blocks[index].block_id for index in seed.pinned_block_indices)
        return replace(
            seed,
            snapshot_id=snapshot_id,
            blocks=tuple(blocks),
            pinned_block_ids=tuple(
                str(value) for value in pinned_ids
                if value is not None),
        )

    def _apply_refreshed_draft(
        self,
        *,
        commitments: Mapping[str, Mapping[str, Any]],
        landscape: SchedulingLandscape,
        sleep_draft: WarmStartSeed | None,
        revision: int,
    ) -> None:
        """Atomically switch the session to a rebuilt, validated draft view."""
        new_snapshot_id = (
            f'{self._base_snapshot_id}-draft-r{revision}'
            if self._base_snapshot_id
            else f'local-snapshot-draft-r{revision}')
        new_snapshot = self._synthesize_snapshot(
            commitments, snapshot_id=new_snapshot_id)
        new_kernel = FastKernel(
            deepcopy(new_snapshot),
            reference_time_utc=self.reference_time_utc,
            horizon_hours=self.horizon_hours,
            physiology_config=self._physiology_config,
            enable_sleep_inertia=self._enable_sleep_inertia,
        )
        new_geometry = geometry_from_kernel(new_kernel)
        effective_snapshot_id = (
            new_geometry.snapshot_id or new_snapshot_id)
        new_landscape = replace(
            landscape, snapshot_id=effective_snapshot_id)
        validate_landscape(new_landscape, new_geometry)
        new_seed = sleep_draft
        if new_seed is not None:
            new_seed = replace(
                new_seed, snapshot_id=effective_snapshot_id)
            # Re-validate the full warm-start contract and pinned identity.
            if any(index >= len(new_seed.blocks)
                   for index in new_seed.pinned_block_indices):
                raise ValueError('pinned block index drift during refresh')
        # Atomic commit of the unified session draft.  The caller-facing
        # ``timeline_snapshot`` copy stays byte-for-byte immutable.
        self._effective_snapshot = new_snapshot
        self.kernel = new_kernel
        self.geometry = new_geometry
        self.snapshot_id = effective_snapshot_id
        self.landscape = new_landscape
        self.sleep_draft = new_seed
        self._commitments = {
            cid: deepcopy(dict(record))
            for cid, record in commitments.items()
        }
        self._draft_revision = revision
        self.last_search_result = None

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
                raw_id = str(raw.get('id', payload['id']))
                record = self._commitments.get(raw_id)
                if record is not None:
                    payload.update({
                        'commitment_id': raw_id,
                        'title': record.get('title', ''),
                        'timing': record['timing'],
                        'locked': record['timing'] == 'fixed',
                        'target_pct': (None if record.get('target_pct') is None
                                       else float(record['target_pct'])),
                        'linked_pull_id': (
                            None if record.get('target_pct') is None
                            else self._linked_pull_id(raw_id)),
                    })
                else:
                    timing = ('fixed' if raw.get('locked', True)
                              else 'flexible')
                    payload.update({
                        'commitment_id': raw_id,
                        'timing': timing,
                        'locked': timing == 'fixed',
                    })
                    if raw.get('title') is not None:
                        payload['title'] = raw.get('title')
                    if raw.get('target_pct') is not None:
                        payload['target_pct'] = float(raw.get('target_pct'))
                if raw.get('locked', True):
                    fixed.append(payload)
                else:
                    flexible.append(payload)
            else:
                other_events.append(payload)
            if kind == 'sleep_actual':
                actual_sleep.append(payload)
        actual_sleep.sort(key=lambda item: (item['start_us'], item['id']))
        commitments_payload = [
            self._serialize_commitment(record)
            for record in self._commitments.values()
        ]
        sleep_projection_blocks = (
            list(self.sleep_draft.blocks)
            if self.sleep_draft is not None else [])
        flexible_projections = project_flexible_commitments(
            list(self._commitments.values()),
            sleep_projection_blocks,
            t0=kernel.t0,
        )
        projection_by_id = {
            projection['id']: projection for projection in flexible_projections
        }
        projection_overlay_keys = (
            'original_start_utc', 'original_end_utc',
            'original_start_us', 'original_end_us', 'original_minutes',
            'intrusion_status',
            'effective_start_us', 'effective_end_us',
            'effective_start_utc', 'effective_end_utc',
            'remaining_us', 'remaining_minutes', 'cropped_us',
            'cropped_minutes', 'remaining_spans', 'fragment_count',
        )
        for payload in flexible:
            cid = str(payload.get('commitment_id', payload.get('id', '')))
            projection = projection_by_id.get(cid)
            if projection is not None:
                payload.update({
                    key: deepcopy(projection[key])
                    for key in projection_overlay_keys
                    if key in projection
                })
        for payload in commitments_payload:
            if payload.get('timing') != 'flexible':
                continue
            projection = projection_by_id.get(str(payload.get('id', '')))
            if projection is not None:
                payload.update({
                    key: deepcopy(projection[key])
                    for key in projection_overlay_keys
                    if key in projection
                })
        sleep_state = self._sleep_conflict_state()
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
            'commitments': commitments_payload,
            'commitment_count': len(commitments_payload),
            'flexible_commitment_projections': deepcopy(
                flexible_projections),
            'other_events': other_events,
        }

        sleep_blocks: list[dict[str, Any]] = []
        evaluation = None
        evaluation_error: str | None = None
        if self.sleep_draft is not None:
            pinned_indices = set(self.sleep_draft.pinned_block_indices)
            pinned_ids = set(self.sleep_draft.pinned_block_ids)
            for index, block in enumerate(self.sleep_draft.blocks):
                start = dt(block.start_utc)
                end = dt(block.end_utc)
                sleep_blocks.append({
                    'index': index,
                    'id': f'sleep-draft-{index + 1}',
                    'block_id': block.block_id,
                    'start_utc': block.start_utc,
                    'end_utc': block.end_utc,
                    'start_us': _relative_us(start, kernel.t0),
                    'end_us': _relative_us(end, kernel.t0),
                    'duration_minutes': (end - start).total_seconds() / 60.0,
                    'role': block.role,
                    'pinned': (index in pinned_indices
                               or (block.block_id is not None
                                   and block.block_id in pinned_ids)),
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
            'sleep_status': sleep_state['sleep_status'],
            'needs_repair': sleep_state['needs_repair'],
            'sleep_needs_repair': sleep_state['sleep_needs_repair'],
            'requires_confirmation': sleep_state['requires_confirmation'],
            'sleep_conflicts': sleep_state['sleep_conflicts'],
            'conflicting_sleep_blocks': sleep_state[
                'conflicting_sleep_blocks'],
            'pinned_sleep_conflict': sleep_state['pinned_sleep_conflict'],
            'conflict_count': sleep_state['conflict_count'],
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
        session_draft = {
            'revision': self._draft_revision,
            'draft_revision': self._draft_revision,
            'snapshot_id': self.snapshot_id,
            'commitment_count': len(commitments_payload),
            'commitments': commitments_payload,
            **sleep_state,
        }
        return {
            'ok': True,
            'tool': 'observe',
            'snapshot_id': self.snapshot_id,
            'draft_revision': self._draft_revision,
            'revision': self._draft_revision,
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
            'commitments': commitments_payload,
            'flexible_commitments': flexible,
            'flexible_commitment_projections': deepcopy(flexible_projections),
            'session_draft': session_draft,
            **sleep_state,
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
    # modify_commitment
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_target_pct(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError('target_pct must be a finite number in [0, 200]')
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 200.0:
            raise ValueError('target_pct must be finite and in [0, 200]')
        return number

    @staticmethod
    def _overlap_between(a_start: int, a_end: int, b_start: int,
                         b_end: int) -> tuple[int, int] | None:
        start = max(a_start, b_start)
        end = min(a_end, b_end)
        if start < end:
            return start, end
        return None

    def _overlap_payload(self, a_start: int, a_end: int, b_start: int,
                         b_end: int) -> dict[str, Any] | None:
        overlap = self._overlap_between(a_start, a_end, b_start, b_end)
        if overlap is None:
            return None
        start_us, end_us = overlap
        overlap_us = end_us - start_us
        return {
            'overlap_start_us': start_us,
            'overlap_end_us': end_us,
            'overlap_start_utc': _iso_utc(self.kernel.t0, start_us),
            'overlap_end_utc': _iso_utc(self.kernel.t0, end_us),
            'overlap_us': overlap_us,
            'overlap_minutes': overlap_us / _US_PER_MINUTE,
            'overlap_hours': overlap_us / _US_PER_HOUR,
        }

    def _hard_duty_spans(self) -> list[dict[str, Any]]:
        spans: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        for raw in self.kernel.events:
            kind = str(raw.get('kind', 'event'))
            if kind not in DUTY_EVENT_KINDS:
                continue
            start = dt(raw['start_utc'])
            end = dt(raw['end_utc'])
            start_us = _relative_us(start, self.kernel.t0)
            end_us = _relative_us(end, self.kernel.t0)
            event_id = str(raw.get('id', 'event'))
            key = (event_id, kind, start_us, end_us)
            if key in seen:
                continue
            seen.add(key)
            spans.append({
                'id': event_id,
                'kind': kind,
                'start_us': start_us,
                'end_us': end_us,
                'start_utc': stamp(start),
                'end_utc': stamp(end),
            })
        spans.sort(key=lambda item: (item['start_us'], item['end_us'],
                                      item['id']))
        return spans

    def _commitment_spans_us(self, record: Mapping[str, Any]
                             ) -> tuple[int, int]:
        start = dt(record['start_utc'])
        end = dt(record['end_utc'])
        return (_relative_us(start, self.kernel.t0),
                _relative_us(end, self.kernel.t0))

    def _union_coverage_diagnostic(self, start_us: int, end_us: int,
                                   hard_spans: Sequence[Mapping[str, Any]]
                                   ) -> dict[str, Any] | None:
        duration_us = end_us - start_us
        if duration_us <= 0 or not hard_spans:
            return None
        clipped: list[tuple[int, int, Mapping[str, Any]]] = []
        for span in hard_spans:
            span_start = max(start_us, int(span['start_us']))
            span_end = min(end_us, int(span['end_us']))
            if span_start < span_end:
                clipped.append((span_start, span_end, span))
        if not clipped:
            return None
        clipped.sort(key=lambda item: (item[0], item[1]))
        merged: list[list[int]] = []
        covering_ids: list[str] = []
        for span_start, span_end, span in clipped:
            if merged and span_start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], span_end)
            else:
                merged.append([span_start, span_end])
            ident = f"{span.get('kind')}:{span.get('id')}"
            if ident not in covering_ids:
                covering_ids.append(ident)
        covered_us = sum(end - start for start, end in merged)
        if covered_us <= 0:
            return None
        if covered_us >= duration_us:
            covering_spans = [
                dict(span) for span in hard_spans
                if max(start_us, int(span['start_us']))
                < min(end_us, int(span['end_us']))
            ]
            return {
                'code': 'fully_covered_by_hard_spans',
                'message': (
                    'rejected without writing: the flexible Commitment '
                    'window is 100% covered by the union of Duty/Flight/'
                    'Commute and fixed Commitment spans'),
                'coverage_fraction': 1.0,
                'covered_us': covered_us,
                'target_us': duration_us,
                'uncovered_us': 0,
                'remaining_open_us': 0,
                'remaining_open_spans': [],
                'remaining_open_intervals': [],
                'remaining_open': [],
                'hard_spans': covering_spans,
                'overlapping_spans': covering_spans,
            }
        remaining_pieces: list[tuple[int, int]] = []
        cursor = start_us
        for span_start, span_end in merged:
            if span_start > cursor:
                remaining_pieces.append((cursor, span_start))
            cursor = max(cursor, span_end)
        if cursor < end_us:
            remaining_pieces.append((cursor, end_us))
        remaining = [
            {
                'start_us': piece_start,
                'end_us': piece_end,
                'start_utc': _iso_utc(self.kernel.t0, piece_start),
                'end_utc': _iso_utc(self.kernel.t0, piece_end),
                'duration_minutes': (piece_end - piece_start) / _US_PER_MINUTE,
            }
            for piece_start, piece_end in remaining_pieces
        ]
        covering_spans = [
            dict(span) for span in hard_spans
            if max(start_us, int(span['start_us']))
            < min(end_us, int(span['end_us']))
        ]
        uncovered_us = max(0, duration_us - covered_us)
        return {
            'code': 'partial_hard_span_overlap',
            'message': (
                'accepted intact: part of the flexible Commitment window '
                'overlaps hard spans; remaining open portion is reported'),
            'coverage_fraction': min(1.0, max(0.0, covered_us / duration_us)),
            'covered_us': covered_us,
            'target_us': duration_us,
            'uncovered_us': uncovered_us,
            'remaining_open_us': uncovered_us,
            'remaining_open_spans': remaining,
            'remaining_open_intervals': remaining,
            'remaining_open': remaining,
            'hard_spans': covering_spans,
            'overlapping_spans': covering_spans,
            'truncated': False,
        }

    def _evaluate_commitment_conflicts(
        self,
        candidate: Mapping[str, Any],
        commitments: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Evaluate the deterministic conflict matrix for one candidate."""
        start_us, end_us = self._commitment_spans_us(candidate)
        duty_spans = self._hard_duty_spans()
        fixed_spans: list[dict[str, Any]] = []
        flexible_spans: list[dict[str, Any]] = []
        for cid, record in commitments.items():
            if cid == candidate['id']:
                continue
            other_start, other_end = self._commitment_spans_us(record)
            payload = {
                'id': cid,
                'commitment_id': cid,
                'kind': 'fixed_commitment'
                if record['timing'] == 'fixed' else 'flexible_commitment',
                'timing': record['timing'],
                'title': record.get('title', ''),
                'start_us': other_start,
                'end_us': other_end,
                'start_utc': record['start_utc'],
                'end_utc': record['end_utc'],
            }
            if record['timing'] == 'fixed':
                fixed_spans.append(payload)
            else:
                flexible_spans.append(payload)

        if candidate['timing'] == 'fixed':
            conflicts: list[dict[str, Any]] = []
            for span in duty_spans:
                overlap = self._overlap_payload(
                    start_us, end_us, int(span['start_us']),
                    int(span['end_us']))
                if overlap is None:
                    continue
                item = {
                    'kind': span['kind'],
                    'type': span['kind'],
                    'id': span['id'],
                    'event_id': span['id'],
                    'start_us': span['start_us'],
                    'end_us': span['end_us'],
                    'start_utc': span['start_utc'],
                    'end_utc': span['end_utc'],
                }
                item.update(overlap)
                conflicts.append(item)
            for span in fixed_spans:
                overlap = self._overlap_payload(
                    start_us, end_us, int(span['start_us']),
                    int(span['end_us']))
                if overlap is None:
                    continue
                item = {
                    'kind': 'fixed_commitment',
                    'type': 'existing_fixed_commitment',
                    'id': span['id'],
                    'commitment_id': span['id'],
                    'timing': 'fixed',
                    'title': span.get('title', ''),
                    'start_us': span['start_us'],
                    'end_us': span['end_us'],
                    'start_utc': span['start_utc'],
                    'end_utc': span['end_utc'],
                }
                item.update(overlap)
                conflicts.append(item)
            if conflicts:
                message = (
                    'rejected without writing: the fixed Commitment '
                    'overlaps an immovable Duty/Flight/Commute span or an '
                    'existing fixed Commitment')
                detail = {
                    'code': 'schedule_overlap',
                    'message': message,
                    'conflicts': conflicts,
                    'conflict_intervals': conflicts,
                    'overlap_count': len(conflicts),
                }
                return {
                    'rejected': True,
                    'code': 'schedule_overlap',
                    'message': message,
                    'conflicts': conflicts,
                    'conflict_intervals': conflicts,
                    'conflict_details': detail,
                    'affected_flexible': [],
                    'coverage_diagnostic': None,
                }
            affected_flexible: list[dict[str, Any]] = []
            for span in flexible_spans:
                overlap = self._overlap_payload(
                    start_us, end_us, int(span['start_us']),
                    int(span['end_us']))
                if overlap is None:
                    continue
                item = {
                    'kind': 'flexible_commitment',
                    'type': 'affected_flexible_commitment',
                    'id': span['id'],
                    'commitment_id': span['id'],
                    'timing': 'flexible',
                    'title': span.get('title', ''),
                    'start_us': span['start_us'],
                    'end_us': span['end_us'],
                    'start_utc': span['start_utc'],
                    'end_utc': span['end_utc'],
                }
                item.update(overlap)
                affected_flexible.append(item)
            return {
                'rejected': False,
                'conflicts': [],
                'affected_flexible': affected_flexible,
                'coverage_diagnostic': None,
            }

        # Flexible Commitment: 100%-covered by Duty/Commute/fixed Commitments
        # is rejected; partial overlap is accepted with an open-portion
        # diagnostic; flexible + flexible overlap is always allowed.
        hard_spans = [
            {**span, 'hard_reason': span.get('kind')}
            for span in duty_spans
        ] + fixed_spans
        coverage = self._union_coverage_diagnostic(
            start_us, end_us, hard_spans)
        if coverage is not None and coverage['code'] == \
                'fully_covered_by_hard_spans':
            detail = {
                'code': 'fully_covered_by_hard_spans',
                'message': coverage['message'],
                'conflicts': coverage['hard_spans'],
                'conflict_intervals': coverage['hard_spans'],
                'coverage_fraction': coverage['coverage_fraction'],
                'covered_us': coverage['covered_us'],
                'target_us': coverage['target_us'],
                'uncovered_us': coverage['uncovered_us'],
                'remaining_open_us': coverage['remaining_open_us'],
                'remaining_open_spans': coverage['remaining_open_spans'],
                'remaining_open': coverage['remaining_open_spans'],
            }
            return {
                'rejected': True,
                'code': 'fully_covered_by_hard_spans',
                'message': coverage['message'],
                'conflicts': coverage['hard_spans'],
                'conflict_intervals': coverage['hard_spans'],
                'conflict_details': detail,
                'coverage_diagnostic': coverage,
                'affected_flexible': [],
            }
        return {
            'rejected': False,
            'conflicts': [],
            'affected_flexible': [],
            'coverage_diagnostic': coverage,
        }

    def _sleep_conflict_entries(
        self,
        commitments: Mapping[str, Mapping[str, Any]],
        sleep_draft: WarmStartSeed | None,
    ) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        if sleep_draft is not None:
            pinned_indices = set(sleep_draft.pinned_block_indices)
            pinned_ids = set(sleep_draft.pinned_block_ids)
            fixed = [
                record for record in commitments.values()
                if record['timing'] == 'fixed'
            ]
            for cid, record in (
                    (record['id'], record) for record in fixed):
                c_start, c_end = self._commitment_spans_us(record)
                for index, block in enumerate(sleep_draft.blocks):
                    b_start = _relative_us(dt(block.start_utc),
                                           self.kernel.t0)
                    b_end = _relative_us(dt(block.end_utc),
                                         self.kernel.t0)
                    overlap = self._overlap_payload(
                        c_start, c_end, b_start, b_end)
                    if overlap is None:
                        continue
                    pinned = (index in pinned_indices
                              or (block.block_id is not None
                                  and block.block_id in pinned_ids))
                    item = {
                        'kind': 'sleep_block',
                        'commitment_id': cid,
                        'block_id': block.block_id,
                        'sleep_index': index,
                        'role': block.role,
                        'pinned': pinned,
                        'start_us': b_start,
                        'end_us': b_end,
                        'start_utc': block.start_utc,
                        'end_utc': block.end_utc,
                    }
                    item.update(overlap)
                    entries.append(item)
        pinned_entries = [item for item in entries if item['pinned']]
        unpinned_entries = [item for item in entries if not item['pinned']]
        pinned_conflict: dict[str, Any] | None = None
        if pinned_entries:
            pinned_conflict = {
                'code': 'pinned_sleep_conflict',
                'status': 'pinned_sleep_conflict',
                'message': (
                    'fixed Commitment overlaps a Pinned Sleep Block; search '
                    'will not silently move, shrink or drop pinned blocks'),
                'requires_confirmation': True,
                'conflicts': pinned_entries,
                'blocks': pinned_entries,
                'block_ids': sorted({
                    item['block_id'] for item in pinned_entries
                    if item['block_id'] is not None}),
            }
        if pinned_entries:
            status = 'pinned_sleep_conflict'
        elif unpinned_entries:
            status = 'needs_repair'
        else:
            status = 'ok'
        return {
            'sleep_status': status,
            'needs_repair': bool(unpinned_entries),
            'sleep_needs_repair': bool(unpinned_entries),
            'requires_confirmation': bool(pinned_entries),
            'sleep_conflicts': entries,
            'conflicting_sleep_blocks': entries,
            'unpinned_sleep_conflicts': unpinned_entries,
            'pinned_sleep_conflict': pinned_conflict,
            'conflict_count': len(entries),
            'pinned_conflict_count': len(pinned_entries),
        }

    def _sleep_conflict_state(self) -> dict[str, Any]:
        return self._sleep_conflict_entries(
            self._commitments, self.sleep_draft)

    def modify_commitment(self, arguments: Mapping[str, Any] | None = None,
                          **kwargs: Any) -> dict[str, Any]:
        args = _merge_arguments(arguments, kwargs)
        allowed = {
            'action', 'commitment_id', 'id', 'title', 'timing',
            'target_pct', 'timezone', 'start_local', 'end_local',
            'start_utc', 'end_utc', 'start', 'end', 'start_us', 'end_us',
        }
        unknown = sorted(set(args) - allowed)
        if unknown:
            return {
                'ok': False,
                'tool': 'modify_commitment',
                'status': 'invalid_arguments',
                'error': f'unknown modify_commitment arguments: {unknown}',
                'written': False,
                'applied': False,
                'draft_revision': self._draft_revision,
                'snapshot_id': self.snapshot_id,
                'error_detail': {
                    'code': 'unknown_arguments', 'arguments': unknown,
                },
            }
        action = args.get('action')
        if action not in ('create', 'update', 'delete'):
            return {
                'ok': False,
                'tool': 'modify_commitment',
                'action': action,
                'status': 'invalid_action',
                'error': (
                    "action must be one of 'create', 'update', 'delete'"),
                'written': False,
                'applied': False,
                'draft_revision': self._draft_revision,
                'snapshot_id': self.snapshot_id,
            }
        time_keys = (
            'start', 'end', 'start_utc', 'end_utc', 'start_local',
            'end_local', 'start_us', 'end_us',
        )
        try:
            def error_result(status: str, error: str, **extra: Any
                             ) -> dict[str, Any]:
                payload = {
                    'ok': False,
                    'tool': 'modify_commitment',
                    'action': action,
                    'status': status,
                    'error': error,
                    'written': False,
                    'applied': False,
                    'draft_revision': self._draft_revision,
                    'snapshot_id': self.snapshot_id,
                    'landscape': _serialize_landscape(self.landscape),
                }
                payload.update(extra)
                return payload

            candidate_commitments: dict[str, dict[str, Any]] = {
                cid: deepcopy(record)
                for cid, record in self._commitments.items()
            }
            if action == 'create':
                title = args.get('title')
                if not isinstance(title, str) or not title.strip():
                    return error_result(
                        'invalid_arguments',
                        'create requires a non-empty title')
                timing = args.get('timing')
                if timing not in ('fixed', 'flexible'):
                    return error_result(
                        'invalid_arguments',
                        "create requires timing 'fixed' or 'flexible'")
                if not any(key in args for key in time_keys):
                    return error_result(
                        'invalid_arguments',
                        'create requires start/end interval arguments')
                interval = _resolve_interval(
                    self.kernel, args, default_timezone=self.timezone_name)
                assert interval is not None
                start_us = int(interval['start_us'])
                end_us = int(interval['end_us'])
                if end_us <= start_us:
                    return error_result(
                        'invalid_window',
                        'commitment window requires start before end')
                if start_us < 0 or end_us > self.kernel.horizon_us:
                    return error_result(
                        'out_of_horizon',
                        'commitment window lies outside the planning horizon')
                target = (DEFAULT_COMMITMENT_TARGET_PCT
                          if 'target_pct' not in args
                          or args.get('target_pct') is None
                          else self._validate_target_pct(args.get('target_pct')))
                provided_id = args.get('commitment_id', args.get('id'))
                if provided_id is not None:
                    if not isinstance(provided_id, str) \
                            or not provided_id.strip():
                        return error_result(
                            'invalid_arguments',
                            'commitment_id must be a non-empty string')
                    cid = provided_id.strip()
                    if cid in candidate_commitments \
                            or cid in self._base_event_ids():
                        return error_result(
                            'duplicate_id',
                            f'commitment id {cid!r} already exists')
                else:
                    cid = self._next_commitment_id()
                metadata = {
                    'timezone': str(interval.get('timezone')
                                    or self.timezone_name),
                }
                record = {
                    'id': cid,
                    'title': title.strip(),
                    'timing': timing,
                    'start_utc': str(interval['start_utc']),
                    'end_utc': str(interval['end_utc']),
                    'target_pct': float(target),
                    'metadata': metadata,
                }
                candidate_commitments[cid] = record
            elif action == 'update':
                cid_raw = args.get('commitment_id', args.get('id'))
                if not isinstance(cid_raw, str) or not cid_raw.strip():
                    return error_result(
                        'invalid_arguments',
                        'update requires commitment_id or id')
                cid = cid_raw.strip()
                if cid not in candidate_commitments:
                    return error_result(
                        'not_found',
                        f'unknown editable commitment {cid!r}')
                updates_present = any(
                    key in args for key in (
                        'title', 'timing', 'target_pct', *time_keys))
                if not updates_present:
                    return error_result(
                        'invalid_arguments',
                        'update requires at least one field to update')
                record = candidate_commitments[cid]
                if 'title' in args:
                    title = args.get('title')
                    if not isinstance(title, str) or not title.strip():
                        return error_result(
                            'invalid_arguments',
                            'title must be a non-empty string')
                    record['title'] = title.strip()
                if 'timing' in args:
                    timing = args.get('timing')
                    if timing not in ('fixed', 'flexible'):
                        return error_result(
                            'invalid_arguments',
                            "timing must be 'fixed' or 'flexible'")
                    record['timing'] = timing
                if 'target_pct' in args:
                    record['target_pct'] = self._validate_target_pct(
                        args.get('target_pct'))
                if any(key in args for key in time_keys):
                    interval = _resolve_interval(
                        self.kernel, args,
                        default_timezone=self.timezone_name)
                    assert interval is not None
                    start_us = int(interval['start_us'])
                    end_us = int(interval['end_us'])
                    if end_us <= start_us:
                        return error_result(
                            'invalid_window',
                            'commitment window requires start before end')
                    if start_us < 0 or end_us > self.kernel.horizon_us:
                        return error_result(
                            'out_of_horizon',
                            'commitment window lies outside the planning '
                            'horizon')
                    record['start_utc'] = str(interval['start_utc'])
                    record['end_utc'] = str(interval['end_utc'])
                    metadata = dict(record.get('metadata') or {})
                    metadata['timezone'] = str(
                        interval.get('timezone') or self.timezone_name)
                    record['metadata'] = metadata
                candidate_commitments[cid] = record
            else:
                cid_raw = args.get('commitment_id', args.get('id'))
                if not isinstance(cid_raw, str) or not cid_raw.strip():
                    return error_result(
                        'invalid_arguments',
                        'delete requires commitment_id or id')
                cid = cid_raw.strip()
                if cid not in candidate_commitments:
                    return error_result(
                        'not_found',
                        f'unknown editable commitment {cid!r}')
                del candidate_commitments[cid]

            if action != 'delete':
                record = candidate_commitments[cid]
                conflict_eval = self._evaluate_commitment_conflicts(
                    record, candidate_commitments)
                if conflict_eval['rejected']:
                    code = conflict_eval['code']
                    return error_result(
                        'conflict',
                        conflict_eval['message'],
                        code=code,
                        conflict_code=code,
                        conflicts=conflict_eval['conflicts'],
                        conflict_intervals=conflict_eval.get(
                            'conflict_intervals', conflict_eval['conflicts']),
                        conflict=conflict_eval['conflict_details'],
                        conflict_details=conflict_eval['conflict_details'],
                        coverage_diagnostic=conflict_eval.get(
                            'coverage_diagnostic'),
                        landscape_unchanged=True,
                    )
            else:
                conflict_eval = {
                    'conflicts': [],
                    'affected_flexible': [],
                    'coverage_diagnostic': None,
                }

            # Build candidate landscape: remove old linked peak (update/delete)
            # and upsert the single linked peak for active commitments.
            existing_linked = self._linked_pull_for(cid)
            removed_linked_pull_id = (
                existing_linked.pull_id
                if existing_linked is not None and action == 'delete'
                else None)
            new_landscape = self.landscape
            if action in ('update', 'delete'):
                new_landscape = replace(
                    new_landscape,
                    pulls=tuple(
                        pull for pull in new_landscape.pulls
                        if pull.linked_commitment_id != cid
                        and pull.pull_id != self._linked_pull_id(cid)))
            if action in ('create', 'update'):
                record = candidate_commitments[cid]
                start_us, end_us = self._commitment_spans_us(record)
                if start_us < 0 or end_us > self.kernel.horizon_us:
                    return error_result(
                        'out_of_horizon',
                        'commitment window lies outside the planning horizon')
                linked_pull = self._make_linked_pull(
                    record, start_us=start_us, end_us=end_us)
                new_landscape = upsert_pull(new_landscape, linked_pull)
            revision = self._draft_revision + 1
            self._apply_refreshed_draft(
                commitments=candidate_commitments,
                landscape=new_landscape,
                sleep_draft=self.sleep_draft,
                revision=revision,
            )
        except (ValueError, TypeError, KeyError, ZoneInfoNotFoundError) as exc:
            return error_result('error', str(exc))

        sleep_state = self._sleep_conflict_state()
        linked_pull = (None if action == 'delete'
                       else self._linked_pull_for(cid))
        response: dict[str, Any] = {
            'ok': True,
            'tool': 'modify_commitment',
            'action': action,
            'status': {
                'create': 'created',
                'update': 'updated',
                'delete': 'deleted',
            }[action],
            'written': True,
            'applied': True,
            'draft_revision': self._draft_revision,
            'revision': self._draft_revision,
            'snapshot_id': self.snapshot_id,
            'commitment_id': cid,
            'linked_commitment_id': None if action == 'delete' else cid,
            'linked_pull_id': (None if linked_pull is None
                               else linked_pull.pull_id),
            'linked_pull': (None if linked_pull is None
                            else _serialize_pull(linked_pull)),
            'landscape': _serialize_landscape(self.landscape),
            'landscape_validated': True,
            'sleep_draft_validated': True,
            'conflicts': [],
            'affected_flexible': conflict_eval.get('affected_flexible', []),
            'affected_flexible_commitments': conflict_eval.get(
                'affected_flexible', []),
            'affected_flexible_windows': conflict_eval.get(
                'affected_flexible', []),
            'coverage_diagnostic': conflict_eval.get('coverage_diagnostic'),
            'partial_coverage': (
                conflict_eval.get('coverage_diagnostic')
                if (conflict_eval.get('coverage_diagnostic') or {}).get(
                    'code') == 'partial_hard_span_overlap' else None),
            **sleep_state,
        }
        if conflict_eval.get('coverage_diagnostic') is not None:
            response['coverage'] = conflict_eval['coverage_diagnostic']
            response['partial_overlap_diagnostic'] = conflict_eval[
                'coverage_diagnostic']
            response['remaining_open_spans'] = conflict_eval[
                'coverage_diagnostic'].get('remaining_open_spans', [])
            response['remaining_open'] = conflict_eval[
                'coverage_diagnostic'].get('remaining_open_spans', [])
        if action == 'delete':
            response['deleted_commitment_id'] = cid
            response['removed_commitment_id'] = cid
            response['removed_linked_pull_id'] = removed_linked_pull_id
            response['removed_pull_id'] = removed_linked_pull_id
            response['commitment'] = None
        else:
            response['commitment'] = self._serialize_commitment(
                self._commitments[cid])
        return response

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
            owned = next(
                (item for item in self.landscape.pulls
                 if item.pull_id == pull_id
                 and item.linked_commitment_id is not None),
                None)
            if owned is not None:
                message = (
                    f'pull {pull_id!r} is a commitment-linked peak owned by '
                    f'{owned.linked_commitment_id!r}; edit it through '
                    'modify_commitment or use an independent pull_id')
                return {
                    'ok': False,
                    'tool': 'modify_landscape',
                    'action': action,
                    'status': 'conflict',
                    'code': 'commitment_linked_peak',
                    'conflict_code': 'commitment_linked_peak',
                    'written': False,
                    'error': message,
                    'conflict': {
                        'code': 'commitment_linked_peak',
                        'message': message,
                        'pull_id': pull_id,
                        'linked_commitment_id': owned.linked_commitment_id,
                    },
                    'landscape': _serialize_landscape(self.landscape),
                    'landscape_unchanged': True,
                }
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
            owned = next(
                (item for item in self.landscape.pulls
                 if item.pull_id == pull_id
                 and item.linked_commitment_id is not None),
                None)
            if owned is not None:
                message = (
                    f'pull {pull_id!r} is a commitment-linked peak owned by '
                    f'{owned.linked_commitment_id!r}; delete or update the '
                    'Commitment through modify_commitment instead')
                return {
                    'ok': False,
                    'tool': 'modify_landscape',
                    'action': action,
                    'status': 'conflict',
                    'code': 'commitment_linked_peak',
                    'conflict_code': 'commitment_linked_peak',
                    'written': False,
                    'error': message,
                    'conflict': {
                        'code': 'commitment_linked_peak',
                        'message': message,
                        'pull_id': pull_id,
                        'linked_commitment_id': owned.linked_commitment_id,
                    },
                    'landscape': _serialize_landscape(self.landscape),
                    'landscape_unchanged': True,
                }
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
            preserved_linked = [
                pull.pull_id for pull in new_landscape.pulls
                if pull.linked_commitment_id is not None
            ]
            removed_independent = [
                pull.pull_id for pull in before.pulls
                if pull.linked_commitment_id is None
            ]
            self.landscape = new_landscape
            return {
                'ok': True,
                'tool': 'modify_landscape',
                'action': action,
                'status': 'reset',
                'written': True,
                'removed_pull_count': len(removed_independent),
                'removed_independent_pull_ids': removed_independent,
                'preserved_linked_pull_ids': preserved_linked,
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

    @staticmethod
    def _canonical_sleep_role(role: Any, start: datetime,
                              end: datetime) -> str:
        if role in ('nap', 'strategic_nap'):
            return 'nap'
        if role in ('main', 'main_sleep'):
            return 'main'
        return ('nap' if (end - start).total_seconds() / 3600.0
                <= 40.0 / 60.0 else 'main')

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
            explicit_id = block.get('block_id')
            if explicit_id is not None and (
                    not isinstance(explicit_id, str)
                    or not explicit_id.strip()):
                raise ValueError(
                    f'blocks[{index}].block_id must be a non-empty string')
            converted.append({
                'start_utc': stamp(start),
                'end_utc': stamp(end),
                'role': self._canonical_sleep_role(
                    block.get('role'), start, end),
                'explicit_block_id': (explicit_id.strip()
                                      if explicit_id is not None else None),
            })
        converted.sort(key=lambda item: (item['start_utc'], item['end_utc']))
        old_seed = self.sleep_draft
        old_blocks = list(old_seed.blocks) if old_seed is not None else []
        used_ids: set[str] = set()
        for item in converted:
            if item['explicit_block_id'] is not None:
                if item['explicit_block_id'] in used_ids:
                    raise ValueError(
                        f"duplicate block_id {item['explicit_block_id']!r}")
                used_ids.add(item['explicit_block_id'])
        matched_old: dict[int, int] = {}
        old_matched: set[int] = set()
        # Explicit IDs first, then exact stable (start, end, role) identity.
        for new_index, item in enumerate(converted):
            explicit = item['explicit_block_id']
            if explicit is None:
                continue
            for old_index, old_block in enumerate(old_blocks):
                if old_block.block_id == explicit:
                    matched_old[new_index] = old_index
                    old_matched.add(old_index)
                    break
        for new_index, item in enumerate(converted):
            if item['explicit_block_id'] is not None:
                item['block_id'] = item['explicit_block_id']
                continue
            found: int | None = None
            for old_index, old_block in enumerate(old_blocks):
                if old_index in old_matched:
                    continue
                if (old_block.start_utc == item['start_utc']
                        and old_block.end_utc == item['end_utc']
                        and old_block.role == item['role']):
                    found = old_index
                    break
            if found is not None and old_blocks[found].block_id is not None:
                item['block_id'] = old_blocks[found].block_id
                matched_old[new_index] = found
                old_matched.add(found)
            else:
                item['block_id'] = self._new_block_id(used_ids)
                if found is not None:
                    matched_old[new_index] = found
                    old_matched.add(found)
        # For explicit ids, record any same-identity old match for pin carry.
        for new_index, item in enumerate(converted):
            if new_index in matched_old:
                continue
            for old_index, old_block in enumerate(old_blocks):
                if old_index in old_matched:
                    continue
                if (old_block.start_utc == item['start_utc']
                        and old_block.end_utc == item['end_utc']
                        and old_block.role == item['role']):
                    matched_old[new_index] = old_index
                    old_matched.add(old_index)
                    break

        pinned_indices_raw: Any = None
        for key in ('pinned', 'pinned_block_indices', 'pinned_indices'):
            if key in arguments and arguments.get(key) is not None:
                pinned_indices_raw = arguments[key]
                break
        pinned_ids_raw: Any = None
        for key in ('pinned_block_ids', 'pinned_ids'):
            if key in arguments and arguments.get(key) is not None:
                pinned_ids_raw = arguments[key]
                break
        pinned_index_set: set[int] = set()
        if pinned_indices_raw is not None:
            if not isinstance(pinned_indices_raw, Sequence) \
                    or isinstance(pinned_indices_raw, (str, bytes)):
                raise ValueError('pinned must be a list of block indices')
            block_id_to_new_index = {
                item['block_id']: index
                for index, item in enumerate(converted)
            }
            for value in pinned_indices_raw:
                if isinstance(value, str):
                    if value not in block_id_to_new_index:
                        raise ValueError(
                            f'unknown pinned block_id {value!r}')
                    pinned_index_set.add(block_id_to_new_index[value])
                    continue
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(
                        'pinned block indices must be integers')
                if value < 0 or value >= len(converted):
                    raise ValueError(
                        f'pinned block index {value} is outside block range')
                pinned_index_set.add(value)
        if pinned_ids_raw is not None:
            if not isinstance(pinned_ids_raw, Sequence) \
                    or isinstance(pinned_ids_raw, (str, bytes)):
                raise ValueError(
                    'pinned_block_ids must be a list of block ids')
            block_id_to_new_index = {
                item['block_id']: index
                for index, item in enumerate(converted)
            }
            for value in pinned_ids_raw:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        'pinned_block_ids entries must be non-empty strings')
                if value not in block_id_to_new_index:
                    raise ValueError(
                        f'unknown pinned block_id {value!r}')
                pinned_index_set.add(block_id_to_new_index[value])
        if pinned_indices_raw is None and pinned_ids_raw is None \
                and old_seed is not None:
            old_pinned_ids = set(old_seed.pinned_block_ids)
            for old_index in old_seed.pinned_block_indices:
                old_block = old_seed.blocks[old_index]
                for new_index, item in enumerate(converted):
                    old_match = matched_old.get(new_index)
                    if old_match == old_index or (
                            old_block.block_id is not None
                            and item['block_id'] == old_block.block_id) or (
                            old_block.block_id is not None
                            and old_block.block_id in old_pinned_ids
                            and (item['start_utc'] == old_block.start_utc
                                 and item['end_utc'] == old_block.end_utc
                                 and item['role'] == old_block.role)):
                        pinned_index_set.add(new_index)
                        break
        pinned = tuple(sorted(pinned_index_set))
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
        parsed_blocks = warm_blocks_from_dicts(converted)
        pinned_ids = tuple(
            parsed_blocks[index].block_id for index in pinned
            if parsed_blocks[index].block_id is not None)
        seed = WarmStartSeed(
            seed_id=str(arguments.get('seed_id') or seed_id),
            source=source,
            snapshot_id=self.snapshot_id,
            blocks=parsed_blocks,
            pinned_block_indices=pinned,
            pinned_block_ids=pinned_ids,
            allow_shift=authority_flag('allow_shift', True),
            allow_resize=authority_flag('allow_resize', True),
            allow_split=authority_flag('allow_split', False),
            allow_delete=authority_flag('allow_delete', False),
            allow_role_change=authority_flag('allow_role_change', False),
            min_continuous_main_minutes=min_continuous,
        )
        before_landscape = self.landscape
        self.sleep_draft = seed
        self.last_search_result = None
        if self.landscape != before_landscape:  # pragma: no cover - invariant
            raise RuntimeError('modify_sleep must never modify the landscape')
        sleep_state = self._sleep_conflict_state()
        serialized_seed = _serialize_seed(seed)
        return {
            'ok': True,
            'tool': 'modify_sleep',
            'status': 'sleep_draft_updated',
            'optimization_seed_only': True,
            'landscape_modified': False,
            'landscape_unchanged': True,
            'draft_revision': self._draft_revision,
            'snapshot_id': self.snapshot_id,
            'seed': serialized_seed,
            'blocks': serialized_seed['blocks'],
            'pinned_block_indices': list(seed.pinned_block_indices),
            'pinned_block_ids': list(seed.pinned_block_ids),
            'authority': dict(seed.authority),
            'landscape': _serialize_landscape(self.landscape),
            **sleep_state,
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
                     max_proposals_per_parent: int,
                     max_blocks: int = 8) -> EventSearchConfig:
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
            max_blocks=int(max_blocks),
            repair_reserved_evaluations=repair_reserve,
            hot_neighborhood_reserved_evaluations=hot_reserve,
            cold_reserved_evaluations=cold_reserve,
            max_warm_seeds=1,
            max_invalid_repair_proposals=64,
        )

    @staticmethod
    def _candidate_seed(kernel: FastKernel, blocks: Sequence[Mapping[str, Any]],
                        *, seed_id: str, snapshot_id: str,
                        pinned_block_indices: Sequence[int] = (),
                        pinned_block_ids: Sequence[str] = ()
                        ) -> WarmStartSeed:
        return WarmStartSeed(
            seed_id=seed_id,
            source='model_draft',
            snapshot_id=snapshot_id,
            blocks=warm_blocks_from_dicts([dict(block) for block in blocks]),
            pinned_block_indices=tuple(pinned_block_indices),
            pinned_block_ids=tuple(pinned_block_ids),
            allow_shift=True,
            allow_resize=True,
            allow_split=False,
            allow_delete=False,
            allow_role_change=False,
        )

    def _pinned_descriptors(
        self, seed: WarmStartSeed | None
    ) -> list[dict[str, Any]]:
        if seed is None:
            return []
        pinned_indices = set(seed.pinned_block_indices)
        pinned_ids = set(seed.pinned_block_ids)
        descriptors: list[dict[str, Any]] = []
        for index, block in enumerate(seed.blocks):
            is_pinned = (index in pinned_indices
                         or (block.block_id is not None
                             and block.block_id in pinned_ids))
            if not is_pinned:
                continue
            start_us = _relative_us(dt(block.start_utc), self.kernel.t0)
            end_us = _relative_us(dt(block.end_utc), self.kernel.t0)
            descriptors.append({
                'block_id': block.block_id,
                'start_utc': block.start_utc,
                'end_utc': block.end_utc,
                'start_us': start_us,
                'end_us': end_us,
                'role': block.role,
            })
        return descriptors

    def _candidate_block_identities(
        self, candidate: EventCandidate
    ) -> list[dict[str, Any]]:
        identities: list[dict[str, Any]] = []
        for raw in candidate.blocks:
            start = dt(raw['start_utc'])
            end = dt(raw['end_utc'])
            start_us = _relative_us(start, self.kernel.t0)
            end_us = _relative_us(end, self.kernel.t0)
            identities.append({
                'block_id': raw.get('block_id'),
                'start_utc': stamp(start),
                'end_utc': stamp(end),
                'start_us': start_us,
                'end_us': end_us,
                'role': self._canonical_sleep_role(
                    raw.get('role'), start, end),
            })
        identities.sort(key=lambda item: (item['start_us'], item['end_us']))
        return identities

    def _candidate_preserves_pinned(
        self, candidate: EventCandidate,
        pinned_descriptors: Sequence[Mapping[str, Any]],
    ) -> bool:
        if not pinned_descriptors:
            return True
        identities = self._candidate_block_identities(candidate)
        for pinned in pinned_descriptors:
            if not any(
                    identity['start_us'] == pinned['start_us']
                    and identity['end_us'] == pinned['end_us']
                    and identity['role'] == pinned['role']
                    for identity in identities):
                return False
        return True

    def _candidate_pinned_indices(
        self, candidate: EventCandidate,
        pinned_descriptors: Sequence[Mapping[str, Any]],
    ) -> tuple[int, ...] | None:
        if not pinned_descriptors:
            return ()
        plan = tuple(sorted(candidate.plan))
        identities = self._candidate_block_identities(candidate)
        used: set[int] = set()
        indices: list[int] = []
        for pinned in pinned_descriptors:
            match_index = None
            for index, identity in enumerate(identities):
                if index in used:
                    continue
                if (identity['start_us'] == pinned['start_us']
                        and identity['end_us'] == pinned['end_us']
                        and identity['role'] == pinned['role']):
                    match_index = index
                    break
            if match_index is None:
                return None
            if plan[match_index] != (pinned['start_us'], pinned['end_us']):
                # Map by interval in the canonical sorted plan instead.
                for plan_index, span in enumerate(plan):
                    if plan_index in used:
                        continue
                    if span == (pinned['start_us'], pinned['end_us']):
                        match_index = plan_index
                        break
            used.add(match_index)
            indices.append(match_index)
        return tuple(sorted(indices))

    def _seed_from_candidate(
        self,
        candidate: EventCandidate,
        *,
        seed_id: str,
        previous_seed: WarmStartSeed | None,
        pinned_descriptors: Sequence[Mapping[str, Any]],
    ) -> WarmStartSeed:
        entries = self._candidate_block_identities(candidate)
        old_blocks = list(previous_seed.blocks) if previous_seed is not None else []
        old_matched: set[int] = set()
        new_block_ids: list[str | None] = [None] * len(entries)
        # 1. Pinned blocks keep their exact stable block_id.
        for pinned in pinned_descriptors:
            pinned_id = pinned.get('block_id')
            if pinned_id is None:
                continue
            for index, entry in enumerate(entries):
                if new_block_ids[index] is not None:
                    continue
                if (entry['start_us'] == pinned['start_us']
                        and entry['end_us'] == pinned['end_us']
                        and entry['role'] == pinned['role']):
                    new_block_ids[index] = str(pinned_id)
                    break
        # 2. Preserve other unchanged block identities.
        for index, entry in enumerate(entries):
            if new_block_ids[index] is not None:
                continue
            for old_index, old_block in enumerate(old_blocks):
                if old_index in old_matched:
                    continue
                if (old_block.start_utc == entry['start_utc']
                        and old_block.end_utc == entry['end_utc']
                        and old_block.role == entry['role']
                        and old_block.block_id is not None):
                    new_block_ids[index] = old_block.block_id
                    old_matched.add(old_index)
                    break
        # 3. Same-topology polish keeps logical block IDs positionally.
        if previous_seed is not None and len(old_blocks) == len(entries):
            for index, entry in enumerate(entries):
                if new_block_ids[index] is not None:
                    continue
                old_block = old_blocks[index]
                if old_block.block_id is not None \
                        and old_block.block_id not in new_block_ids:
                    new_block_ids[index] = old_block.block_id
        used_ids = {
            block_id for block_id in new_block_ids
            if block_id is not None
        }
        for index in range(len(entries)):
            if new_block_ids[index] is None:
                new_block_ids[index] = self._new_block_id(used_ids)
        blocks: list[dict[str, Any]] = []
        for index, entry in enumerate(entries):
            blocks.append({
                'block_id': new_block_ids[index],
                'start_utc': entry['start_utc'],
                'end_utc': entry['end_utc'],
                'role': entry['role'],
            })
        pinned_indices: list[int] = []
        pinned_ids: list[str] = []
        for pinned in pinned_descriptors:
            for index, entry in enumerate(entries):
                if (entry['start_us'] == pinned['start_us']
                        and entry['end_us'] == pinned['end_us']
                        and entry['role'] == pinned['role']):
                    if index not in pinned_indices:
                        pinned_indices.append(index)
                        pinned_ids.append(str(new_block_ids[index]))
                    break
        return WarmStartSeed(
            seed_id=seed_id,
            source='model_draft',
            snapshot_id=self.snapshot_id,
            blocks=warm_blocks_from_dicts(blocks),
            pinned_block_indices=tuple(sorted(pinned_indices)),
            pinned_block_ids=tuple(
                str(new_block_ids[index]) for index in sorted(pinned_indices)),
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
            'max_blocks',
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
        max_blocks = args.get('max_blocks', 8)
        if isinstance(max_blocks, bool) or not isinstance(max_blocks, int) \
                or max_blocks < 1:
            raise ValueError('max_blocks must be a positive integer')

        sleep_state_before = self._sleep_conflict_state()
        if sleep_state_before['pinned_sleep_conflict'] is not None:
            conflict = sleep_state_before['pinned_sleep_conflict']
            return {
                'ok': False,
                'tool': 'search',
                'status': 'pinned_sleep_conflict',
                'code': 'pinned_sleep_conflict',
                'conflict_code': 'pinned_sleep_conflict',
                'error': (
                    'search refused: a fixed Commitment conflicts with a '
                    'Pinned Sleep Block; pinned blocks are never silently '
                    'moved, shrunk or dropped'),
                'blocked': True,
                'main': None,
                'recommendation': None,
                'alternatives': [],
                'deduplicated_alternatives': [],
                'lifestyle_picks': {
                    'more_daytime': None,
                    'less_fatigue': None,
                    'reserve_first': None,
                },
                'policy_picks': {
                    'balanced': None, 'more_daytime': None,
                    'less_fatigue': None, 'reserve_first': None,
                },
                'pinned_sleep_conflict': conflict,
                'conflicts': sleep_state_before['sleep_conflicts'],
                'sleep_conflicts': sleep_state_before['sleep_conflicts'],
                'draft_revision': self._draft_revision,
                'snapshot_id': self.snapshot_id,
                'sleep_status': sleep_state_before['sleep_status'],
                'needs_repair': sleep_state_before['needs_repair'],
                'sleep_needs_repair': sleep_state_before['needs_repair'],
                'sleep_draft': (None if self.sleep_draft is None
                                else _serialize_seed(self.sleep_draft)),
                'landscape': _serialize_landscape(self.landscape),
            }

        seed = self.sleep_draft
        pinned_descriptors = self._pinned_descriptors(seed)
        use_warm = seed is not None and not cold_start
        mode = 'warm' if use_warm else 'cold'
        polish_info: dict[str, Any] | None = None
        landscape = self.landscape
        if use_warm:
            assert seed is not None
            config = self._warm_config(max_evaluations, max_proposals,
                                       max_blocks=max_blocks)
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
                max_blocks=int(max_blocks),
            )
            cold_initial_blocks: list[list[dict[str, Any]]] = []
            if pinned_descriptors:
                pinned_seed_blocks = [
                    {
                        'id': str(descriptor.get('block_id')
                                  or f'sleep-pin-{index + 1}'),
                        'block_id': descriptor.get('block_id'),
                        'start_utc': descriptor['start_utc'],
                        'end_utc': descriptor['end_utc'],
                        'role': descriptor['role'],
                        'timezone': self.timezone_name,
                    }
                    for index, descriptor in enumerate(pinned_descriptors)
                ]
                cold_initial_blocks.append(pinned_seed_blocks)
                if seed is not None and len(seed.blocks) > len(
                        pinned_descriptors):
                    cold_initial_blocks.append([
                        {
                            'id': block.block_id or f'sleep-seed-{index + 1}',
                            'block_id': block.block_id,
                            'start_utc': block.start_utc,
                            'end_utc': block.end_utc,
                            'role': block.role,
                            'timezone': self.timezone_name,
                        }
                        for index, block in enumerate(seed.blocks)
                    ])
            result = run_event_search(
                self.kernel, config=config,
                initial_blocks=cold_initial_blocks,
                landscape=landscape)

        candidates_by_plan: dict[tuple[tuple[int, int], ...], EventCandidate] = {
            candidate.plan: candidate for candidate in result.valid_pool
        }
        raw_valid_pool_size = len(candidates_by_plan)
        active_flexible_records = [
            record for record in self._commitments.values()
            if record.get('timing') == 'flexible'
        ]
        projections_by_plan: dict[
            tuple[tuple[int, int], ...], list[dict[str, Any]]
        ] = {}

        def candidate_projections(
            candidate: EventCandidate,
        ) -> list[dict[str, Any]]:
            cached = projections_by_plan.get(candidate.plan)
            if cached is None:
                cached = project_flexible_commitments(
                    active_flexible_records,
                    candidate.blocks,
                    t0=self.kernel.t0,
                )
                projections_by_plan[candidate.plan] = cached
            return cached

        def forbidden_intrusion_reason(
            candidate: EventCandidate,
        ) -> tuple[str | None, list[dict[str, Any]]]:
            projections = candidate_projections(candidate)
            statuses = [
                item['intrusion_status'] for item in projections
            ]
            forbidden = [
                status for status in statuses
                if status not in ALLOWED_INTRUSION_STATUSES
            ]
            if not forbidden:
                return None, projections
            if 'mid_split' in forbidden:
                return 'mid_split', projections
            return 'fully_covered', projections

        def ensure_intent(candidate: EventCandidate) -> float:
            if candidate.intent_waking_hours is not None:
                return float(candidate.intent_waking_hours)
            fresh = self.kernel.evaluate(
                [dict(block) for block in candidate.blocks])
            intent = intent_objective_for_evaluation(
                fresh, landscape, self.geometry)
            return float(intent[0])

        if pinned_descriptors:
            for plan in list(candidates_by_plan):
                if not self._candidate_preserves_pinned(
                        candidates_by_plan[plan], pinned_descriptors):
                    del candidates_by_plan[plan]

        # Flexible Commitment intrusion promotion gate: only intact and
        # single-side cropped candidates may enter frontier selection or
        # continuous-polish promotion.  The input Landscape (including every
        # commitment-linked peak) is never modified for any candidate.
        discrete_filter_counts = {'mid_split': 0, 'fully_covered': 0}
        discrete_filtered_total = 0
        for plan in list(candidates_by_plan):
            reason, _ = forbidden_intrusion_reason(candidates_by_plan[plan])
            if reason is None:
                continue
            del candidates_by_plan[plan]
            discrete_filtered_total += 1
            discrete_filter_counts[reason] += 1
        polish_filter_counts = {'mid_split': 0, 'fully_covered': 0}
        polish_filtered_total = 0

        if use_warm and candidates_by_plan:
            pool_list = sorted(candidates_by_plan.values(),
                               key=lambda candidate: candidate.plan)
            intent_vector = lambda candidate: candidate.intent_objective
            polished_seed = _pick_balanced(
                _frontier_items(pool_list, intent_vector), intent_vector)
            if polished_seed is not None:
                mapped_pins = self._candidate_pinned_indices(
                    polished_seed, pinned_descriptors)
                refine = continuous_cooperative_refine(
                    self.kernel, polished_seed.plan, landscape=landscape,
                    config=CooperativeRefinementConfig(
                        max_evaluations=int(refine_evaluations)),
                    pinned_block_indices=(mapped_pins
                                          if mapped_pins is not None else ()),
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
                    'pinned_block_indices': (
                        list(mapped_pins) if mapped_pins is not None else None),
                    'promoted': False,
                    'rejected_by_intrusion': False,
                    'rejection_status': None,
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
                        reason, _ = forbidden_intrusion_reason(polished)
                        if reason is not None:
                            polish_filtered_total += 1
                            polish_filter_counts[reason] += 1
                            polish_info['rejected_by_intrusion'] = True
                            polish_info['rejection_status'] = reason
                        elif self._candidate_preserves_pinned(
                                polished, pinned_descriptors):
                            candidates_by_plan[polished.plan] = polished
                            polish_info['promoted'] = True

        candidate_filter = {
            'valid_pool_size': raw_valid_pool_size,
            'mid_split': (discrete_filter_counts['mid_split']
                          + polish_filter_counts['mid_split']),
            'fully_covered': (discrete_filter_counts['fully_covered']
                              + polish_filter_counts['fully_covered']),
            'discrete_mid_split': discrete_filter_counts['mid_split'],
            'discrete_fully_covered': discrete_filter_counts[
                'fully_covered'],
            'discrete_filtered_total': discrete_filtered_total,
            'polish_mid_split': polish_filter_counts['mid_split'],
            'polish_fully_covered': polish_filter_counts[
                'fully_covered'],
            'polish_rejected_total': polish_filtered_total,
            'filtered_total': discrete_filtered_total + polish_filtered_total,
            'eligible_total': len(candidates_by_plan),
        }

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
            commitment_projections = deepcopy(candidate_projections(candidate))
            result_payload['flexible_commitments'] = commitment_projections
            result_payload['flexible_commitment_projections'] = deepcopy(
                commitment_projections)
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
            try:
                self.sleep_draft = self._seed_from_candidate(
                    main_candidate,
                    seed_id=f'search-result-{self._turn + 1}',
                    previous_seed=seed,
                    pinned_descriptors=pinned_descriptors)
            except ValueError:
                pass
        self.last_search_result = result
        self._turn += 1
        sleep_state = self._sleep_conflict_state()
        preserved_pinned_ids = (
            list(self.sleep_draft.pinned_block_ids)
            if self.sleep_draft is not None else [])
        preserved_pinned_indices = (
            list(self.sleep_draft.pinned_block_indices)
            if self.sleep_draft is not None else [])
        return {
            'ok': True,
            'tool': 'search',
            'mode': mode,
            'warm_started': mode == 'warm',
            'cold_start': mode == 'cold',
            'cold_start_requested': bool(cold_start),
            'draft_revision': self._draft_revision,
            'snapshot_id': self.snapshot_id,
            'main': main_payload,
            'recommendation': main_payload,
            'flexible_commitments': (
                deepcopy(main_payload['flexible_commitments'])
                if main_payload is not None else []),
            'flexible_commitment_projections': (
                deepcopy(main_payload['flexible_commitment_projections'])
                if main_payload is not None else []),
            'candidate_filter': candidate_filter,
            'candidate_filter_diagnostics': deepcopy(candidate_filter),
            'filter_diagnostics': deepcopy(candidate_filter),
            'filtered_mid_split': candidate_filter['mid_split'],
            'filtered_fully_covered': candidate_filter['fully_covered'],
            'filtered_candidate_count': candidate_filter['filtered_total'],
            'post_polish_rejected_count': candidate_filter[
                'polish_rejected_total'],
            'no_eligible_candidates': main_candidate is None,
            'promotion_status': ('promoted' if main_candidate is not None
                                 else 'no_eligible_candidates'),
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
            'raw_valid_pool_size': raw_valid_pool_size,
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
                'eligible_candidates': len(candidates),
                'candidate_filter': deepcopy(candidate_filter),
            },
            'polish': polish_info,
            'sleep_draft': (None if self.sleep_draft is None
                            else _serialize_seed(self.sleep_draft)),
            'pinned_block_ids': preserved_pinned_ids,
            'pinned_block_indices': preserved_pinned_indices,
            'pinned_blocks_preserved': bool(
                len(preserved_pinned_ids) == len(pinned_descriptors)),
            'conflicts': sleep_state['sleep_conflicts'],
            'sleep_conflicts': sleep_state['sleep_conflicts'],
            'conflicting_sleep_blocks': sleep_state[
                'conflicting_sleep_blocks'],
            'conflict_count': sleep_state['conflict_count'],
            'hard_conflicts': sleep_state['sleep_conflicts'],
            'resolved_sleep_conflicts': (
                len(sleep_state_before['sleep_conflicts'])
                - len(sleep_state['sleep_conflicts'])),
            **sleep_state,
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


def modify_commitment(session: PlannerToolSession,
                      arguments: Mapping[str, Any] | None = None,
                      **kwargs: Any) -> dict[str, Any]:
    return session.modify_commitment(arguments, **kwargs)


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
tool_modify_commitment = modify_commitment
tool_modify_landscape = modify_landscape
tool_modify_sleep = modify_sleep
tool_search = search
