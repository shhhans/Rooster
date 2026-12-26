"""Pure deterministic Flexible Commitment sleep-intrusion projection.

Every active ``flexible`` Commitment owns a UTC half-open window
``[c_start, c_end)``.  A candidate Sleep Plan intrudes on that window by the
union of its sleep block intervals.  This module subtracts that union and
returns exactly one of five mutually exclusive classifications:

- ``intact``: zero positive overlap (touching endpoints count as intact);
- ``cropped_left``: a single contiguous remaining window cropped on its left
  edge (for example gym ``15:00-16:00`` minus sleep ``14:00-15:30`` leaves
  ``15:30-16:00``);
- ``cropped_right``: a single contiguous remaining window cropped on its right
  edge (for example gym ``15:00-16:00`` minus sleep ``15:30-17:00`` leaves
  ``15:00-15:30``);
- ``mid_split``: two or more disjoint non-empty remaining intervals;
- ``fully_covered``: no remaining time at all.

The helpers are pure: they never mutate the input Commitment, Snapshot,
Landscape or sleep blocks, and they never convert ``flexible`` to ``fixed``.
Both ``observe`` and ``search`` call them so draft inspection and search
results always share one deterministic projection.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

from app.contracts.time import dt, stamp

__all__ = [
    'INTRUSION_STATUSES',
    'ALLOWED_INTRUSION_STATUSES',
    'FORBIDDEN_INTRUSION_STATUSES',
    'US_PER_MINUTE',
    'sleep_intervals_us',
    'classify_flexible_intrusion',
    'project_flexible_commitments',
]

US_PER_MINUTE = 60_000_000
INTRUSION_STATUSES = (
    'intact',
    'cropped_left',
    'cropped_right',
    'mid_split',
    'fully_covered',
)
ALLOWED_INTRUSION_STATUSES = frozenset(
    ('intact', 'cropped_left', 'cropped_right'))
FORBIDDEN_INTRUSION_STATUSES = frozenset(('mid_split', 'fully_covered'))


def _relative_us(instant: datetime, origin: datetime) -> int:
    delta = instant - origin
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def _iso_utc(t0: datetime, rel_us: int) -> str:
    instant = t0 + timedelta(microseconds=int(rel_us))
    return stamp(instant)


def _block_bounds_us(block: Any, *, t0: datetime) -> tuple[int, int]:
    if isinstance(block, Mapping):
        start_raw = block.get('start_utc')
        end_raw = block.get('end_utc')
        if start_raw is not None and end_raw is not None:
            return (
                _relative_us(dt(str(start_raw)), t0),
                _relative_us(dt(str(end_raw)), t0),
            )
        start_us = block.get('start_us')
        end_us = block.get('end_us')
        if start_us is not None and end_us is not None:
            return int(start_us), int(end_us)
        raise ValueError('sleep block requires start_utc/end_utc or us bounds')
    start_raw = getattr(block, 'start_utc', None)
    end_raw = getattr(block, 'end_utc', None)
    if start_raw is None or end_raw is None:
        raise ValueError('sleep block requires start_utc/end_utc')
    return (
        _relative_us(dt(str(start_raw)), t0),
        _relative_us(dt(str(end_raw)), t0),
    )


def sleep_intervals_us(
    sleep_blocks: Sequence[Any] | None,
    *,
    t0: datetime,
) -> list[tuple[int, int]]:
    """Normalize sleep blocks into sorted positive half-open UTC-us spans."""
    intervals: list[tuple[int, int]] = []
    for block in sleep_blocks or ():
        start_us, end_us = _block_bounds_us(block, t0=t0)
        if end_us > start_us:
            intervals.append((int(start_us), int(end_us)))
    intervals.sort()
    return intervals


def _merge_clipped_intervals(
    intervals: Sequence[tuple[int, int]],
    *,
    start_us: int,
    end_us: int,
) -> list[tuple[int, int]]:
    clipped: list[tuple[int, int]] = []
    for raw_start, raw_end in intervals:
        a = max(int(start_us), int(raw_start))
        b = min(int(end_us), int(raw_end))
        if a < b:
            clipped.append((a, b))
    clipped.sort()
    merged: list[tuple[int, int]] = []
    for a, b in clipped:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _subtract(
    start_us: int,
    end_us: int,
    blocked: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    remaining: list[tuple[int, int]] = []
    cursor = int(start_us)
    for a, b in blocked:
        if a > cursor:
            remaining.append((cursor, a))
        cursor = max(cursor, b)
        if cursor >= end_us:
            break
    if cursor < end_us:
        remaining.append((cursor, end_us))
    return remaining


def classify_flexible_intrusion(
    start_us: int,
    end_us: int,
    sleep_intervals: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """Classify one flexible Commitment ``[start_us, end_us)`` against sleep."""
    start_us = int(start_us)
    end_us = int(end_us)
    duration_us = max(0, end_us - start_us)
    blocked = _merge_clipped_intervals(
        sleep_intervals, start_us=start_us, end_us=end_us)
    remaining = _subtract(start_us, end_us, blocked)
    remaining_us = sum(b - a for a, b in remaining)
    cropped_us = max(0, duration_us - remaining_us)
    if not blocked:
        status = 'intact'
    elif not remaining:
        status = 'fully_covered'
    elif len(remaining) >= 2:
        status = 'mid_split'
    else:
        piece_start, piece_end = remaining[0]
        if piece_start > start_us:
            # Left edge cropped.  When both edges are trimmed but the middle
            # still forms one continuous piece, deterministic tie-break keeps
            # the left-cropped classification.
            status = 'cropped_left'
        elif piece_end < end_us:
            status = 'cropped_right'
        else:
            status = 'intact'

    if not remaining:
        effective_start_us = None
        effective_end_us = None
    else:
        effective_start_us = remaining[0][0]
        effective_end_us = remaining[-1][1]

    return {
        'intrusion_status': status,
        'remaining_us': remaining_us,
        'cropped_us': cropped_us,
        'remaining_minutes': remaining_us / US_PER_MINUTE,
        'cropped_minutes': cropped_us / US_PER_MINUTE,
        'effective_start_us': effective_start_us,
        'effective_end_us': effective_end_us,
        'remaining_intervals_us': remaining,
    }


def _serialize_span(start_us: int, end_us: int, t0: datetime
                    ) -> dict[str, Any]:
    return {
        'start_us': int(start_us),
        'end_us': int(end_us),
        'start_utc': _iso_utc(t0, start_us),
        'end_utc': _iso_utc(t0, end_us),
        'duration_minutes': (int(end_us) - int(start_us)) / US_PER_MINUTE,
    }


def project_flexible_commitments(
    commitments: Sequence[Mapping[str, Any]],
    sleep_blocks: Sequence[Any] | None,
    *,
    t0: datetime,
) -> list[dict[str, Any]]:
    """Project every active ``flexible`` Commitment against one Sleep Plan.

    The returned dictionaries preserve the original Commitment window and
    ``timing='flexible'`` while exposing the non-destructive visible remaining
    window (``effective_start_utc`` / ``effective_end_utc`` /
    ``remaining_minutes`` / ``cropped_minutes``) and ``intrusion_status``.
    """
    intervals = sleep_intervals_us(sleep_blocks, t0=t0)
    records = [
        record for record in commitments
        if isinstance(record, Mapping)
        and str(record.get('timing')) == 'flexible'
    ]
    records.sort(key=lambda record: (
        dt(str(record['start_utc'])),
        dt(str(record['end_utc'])),
        str(record.get('id', '')),
    ))
    projections: list[dict[str, Any]] = []
    for record in records:
        start = dt(str(record['start_utc']))
        end = dt(str(record['end_utc']))
        start_us = _relative_us(start, t0)
        end_us = _relative_us(end, t0)
        classified = classify_flexible_intrusion(
            start_us, end_us, intervals)
        remaining = classified.pop('remaining_intervals_us')
        effective_start_us = classified['effective_start_us']
        effective_end_us = classified['effective_end_us']
        cid = str(record.get('id', ''))
        projection: dict[str, Any] = {
            'id': cid,
            'commitment_id': cid,
            'kind': 'commitment',
            'title': str(record.get('title', '') or ''),
            'timing': 'flexible',
            'locked': False,
            'start_us': start_us,
            'end_us': end_us,
            'start_utc': stamp(start),
            'end_utc': stamp(end),
            'original_start_us': start_us,
            'original_end_us': end_us,
            'original_start_utc': stamp(start),
            'original_end_utc': stamp(end),
            'original_minutes': (end_us - start_us) / US_PER_MINUTE,
            'intrusion_status': classified['intrusion_status'],
            'effective_start_us': effective_start_us,
            'effective_end_us': effective_end_us,
            'effective_start_utc': (
                None if effective_start_us is None
                else _iso_utc(t0, effective_start_us)),
            'effective_end_utc': (
                None if effective_end_us is None
                else _iso_utc(t0, effective_end_us)),
            'remaining_us': classified['remaining_us'],
            'remaining_minutes': classified['remaining_minutes'],
            'cropped_us': classified['cropped_us'],
            'cropped_minutes': classified['cropped_minutes'],
            'remaining_spans': [
                _serialize_span(a, b, t0) for a, b in remaining
            ],
            'fragment_count': len(remaining),
        }
        if record.get('target_pct') is not None:
            projection['target_pct'] = float(record['target_pct'])
        projections.append(projection)
    return projections
