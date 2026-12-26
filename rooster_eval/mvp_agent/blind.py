"""Export anonymized shuffled blind-judgment materials for the M4 suite.

The blind pack contains ONLY an anonymous label, the raw user utterance per
turn, and a concise summary of the real initial ``observe`` output in the
default Home Port wall clock (``Asia/Shanghai``, UTC+8).  It never contains
gold answers, expected solutions, scores, implementation details, semantic
case ids or scenario fixture ids.  The anonymous-label to real-case-id map is
written separately so it is opened only after blind judgment is complete.
"""
from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import random
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from app.contracts.time import dt, stamp

from .constants import HOME_TIMEZONE
from .session import create_mvp_session
from .suite import MvpAgentSuite, build_suite

SHANGHAI = ZoneInfo(HOME_TIMEZONE)


def _local(instant) -> str:
    return instant.astimezone(SHANGHAI).strftime('%Y-%m-%d %H:%M %a')


def _at_relative(t0, relative_us: int) -> str:
    return _local(t0 + timedelta(microseconds=int(relative_us)))


def summarize_initial_observe(case) -> str:
    """Summarize the real initial ``observe`` state in Home Port wall time."""
    session = create_mvp_session(case.scenario, case.preseed_landscape_ops)
    observed = session.observe()
    t0 = dt(observed['reference_time_utc'])
    profile = observed.get('profile') or {}
    schedule = observed.get('schedule') or {}
    gate = observed.get('sleep_and_gate') or {}
    baseline = observed.get('landscape_baseline') or {}
    pulls_block = observed.get('landscape_pulls') or {}
    lines: list[str] = []

    lines.append(
        f"- Reference time (Asia/Shanghai, UTC+8): {_local(t0)} "
        f"(UTC {stamp(t0)})")
    lines.append(
        f"- Planning horizon end: "
        f"{_local(dt(observed['horizon_end_utc']))}")
    lines.append(
        "- Profile: "
        f"home_timezone={profile.get('home_timezone')}, "
        f"preferred_sleep_start_hour="
        f"{profile.get('preferred_sleep_start_hour')}, "
        f"habit_wake_local={profile.get('habit_wake_local')}, "
        f"sleep_need_hours={profile.get('sleep_need_hours')}")

    commitments = schedule.get('commitments') or []
    if commitments:
        lines.append(f"- Existing commitments ({len(commitments)}):")
        for item in commitments:
            lines.append(
                f"  - [{_at_relative(t0, item['start_us'])} -> "
                f"{_at_relative(t0, item['end_us'])}] "
                f"title={item.get('title')!r} timing={item.get('timing')} "
                f"locked={item.get('locked')}")
    else:
        lines.append('- Existing commitments: 0')

    events: list[tuple[int, int, str]] = []
    for group, label in (('duty', 'duty'), ('commute', 'commute')):
        for event in schedule.get(group) or ():
            detail = str(event.get('kind') or label)
            if event.get('flight_id'):
                detail += f" {event['flight_id']}"
            events.append((int(event['start_us']), int(event['end_us']),
                           detail))
    events.sort(key=lambda item: (item[0], item[1], item[2]))
    lines.append(
        f"- Duty/Flight/Commute spans ({len(events)}):")
    for start_us, end_us, detail in events:
        lines.append(
            f"  - [{_at_relative(t0, start_us)} -> "
            f"{_at_relative(t0, end_us)}] {detail}")

    free_windows = schedule.get('free_windows') or []
    lines.append(f"- Free windows ({len(free_windows)}):")
    for window in free_windows:
        lines.append(
            f"  - [{_at_relative(t0, window['start_us'])} -> "
            f"{_at_relative(t0, window['end_us'])}]")

    actual_sleep = schedule.get('actual_sleep') or []
    lines.append(
        f"- Actual Sleep history: {len(actual_sleep)} completed block(s)")
    for event in actual_sleep[-3:]:
        lines.append(
            f"  - [{_at_relative(t0, event['start_us'])} -> "
            f"{_at_relative(t0, event['end_us'])}] "
            f"role={event.get('role')}")

    sleep_blocks = gate.get('sleep_blocks') or []
    lines.append(
        f"- Initial sleep plan draft ({len(sleep_blocks)} block(s), "
        f"sleep_status={observed.get('sleep_status')}, "
        f"gate_passed={gate.get('gate_passed')}, "
        f"conflict_count={observed.get('conflict_count')}):")
    for block in sleep_blocks:
        lines.append(
            f"  - [{_at_relative(t0, block['start_us'])} -> "
            f"{_at_relative(t0, block['end_us'])}] "
            f"role={block.get('role')} pinned={block.get('pinned')}")

    pulls = pulls_block.get('pulls') or []
    lines.append(
        "- Waking Landscape baseline: "
        f"baseline_mode={baseline.get('baseline_mode')}, "
        f"edge_tau_hours={baseline.get('edge_tau_hours')}")
    if pulls:
        lines.append(f"- Existing Waking Landscape pulls ({len(pulls)}):")
        for pull in pulls:
            ownership = ('independent'
                         if pull.get('linked_commitment_id') is None
                         else f"linked:{pull.get('linked_commitment_id')}")
            lines.append(
                f"  - [{_at_relative(t0, pull['start_us'])} -> "
                f"{_at_relative(t0, pull['end_us'])}] "
                f"target_pct={pull.get('target_pct')} "
                f"tau_hours={pull.get('tau_hours')} "
                f"inferred={pull.get('inferred')} ownership={ownership} "
                f"pull_id={pull.get('pull_id')}")
    else:
        lines.append('- Existing Waking Landscape pulls: 0')
    return '\n'.join(lines)


def build_blind_pack(suite: MvpAgentSuite | None = None, *, seed: int = 99
                     ) -> tuple[str, dict[str, str], list[tuple[str, Any]]]:
    if suite is None:
        suite = build_suite()
    order = list(suite.cases)
    random.Random(int(seed)).shuffle(order)
    lines: list[str] = [
        '# M4 MVP Agent Blind Review Pack',
        '',
        'Each item lists only the anonymous label, the raw user utterance(s) '
        'by turn, and a summary of the real initial observe output in the '
        'Home Port wall clock (Asia/Shanghai, UTC+8).',
        '',
    ]
    mapping: dict[str, str] = {}
    ordered: list[tuple[str, Any]] = []
    for index, case in enumerate(order, start=1):
        label = f'B{index:02d}'
        mapping[label] = case.case_id
        ordered.append((label, case))
        lines.append(f'## {label}')
        lines.append('')
        for turn_index, message in enumerate(case.turns, start=1):
            lines.append(f'**Turn {turn_index} user message:** {message}')
            lines.append('')
        lines.append('**Initial observe summary (Asia/Shanghai, UTC+8):**')
        lines.append('')
        lines.append(summarize_initial_observe(case))
        lines.append('')
    return '\n'.join(lines).rstrip() + '\n', mapping, ordered


def export_blind_pack(*, pack_path: str | Path, map_path: str | Path,
                      suite: MvpAgentSuite | None = None, seed: int = 99
                      ) -> dict[str, Any]:
    pack_text, mapping, ordered = build_blind_pack(suite, seed=seed)
    pack_file = Path(pack_path)
    map_file = Path(map_path)
    pack_file.parent.mkdir(parents=True, exist_ok=True)
    map_file.parent.mkdir(parents=True, exist_ok=True)
    pack_file.write_text(pack_text, encoding='utf-8', newline='\n')
    map_file.write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2, sort_keys=True)
        + '\n', encoding='utf-8', newline='\n')
    return {
        'pack_path': str(pack_file),
        'map_path': str(map_file),
        'count': len(ordered),
        'labels': [label for label, _case in ordered],
        'mapping': mapping,
    }


__all__ = [
    'summarize_initial_observe', 'build_blind_pack', 'export_blind_pack',
]
