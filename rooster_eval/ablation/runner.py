"""Offline ablation runner: arms, sampling, fallback, robustness views, traces.

Per (scenario, arm, sample) the runner:

1. runs the arm through the pluggable registry (``instinctive`` is
   deterministic and therefore computed once per scenario and replicated
   across samples, keeping the sampling denominator identical for every arm);
2. classifies the arm's native plan through the Layer 2 Strict Validity Gate
   (arm-level ``schema_error`` / ``provider_error`` /
   ``no_valid_sleep_placement`` take precedence);
3. replaces every gate-failing native plan with the scenario's Instinctive
   Sleeper plan (the unified fallback), so all arms are compared over the
   exact same full denominator;
4. evaluates the plan on three views -- planned 120 h, realized-sleep
   sensitivity 120 h, and the 144 h combination with the 24 h Instinctive
   recovery tail appended after ``t0 + 120 h`` (candidate-independent, so no
   arm can exploit the tail; end-of-horizon all-nighters still show in the
   144 h trajectory);
5. counts duty-adjacent short main-sleep fragments (Issue #24 diagnostic,
   never a gate rule).

Every sample run is appended to the JSONL trace with prompts, raw outputs,
per-round tool calls and gate diagnostics, provider usage/latency (unknown
fields preserved as ``None``), the full Layer 2 evaluation outputs and
git/code/fixture fingerprints.

Issue #27 resilience semantics (when ``RunConfig.output_dir`` is set):

- every completed ``(scenario, arm, sample)`` unit is appended atomically to
  ``traces.jsonl`` under a lock with ``flush()`` + ``os.fsync()`` (no
  round-level half-done checkpoints), so an interrupted run keeps every
  completed sample;
- a non-empty existing ``traces.jsonl`` is never clobbered silently: pass
  ``--resume`` (skip finished samples, re-run ``provider_error`` ones,
  append new results) or ``--overwrite`` (erase the four artifacts and
  start over); the two flags are mutually exclusive;
- ``progress.json`` is atomically rewritten (temp file + ``os.replace``)
  after every completed sample and after resume initialization, and a
  progress line is printed to stderr per sample;
- the final ``report.json`` / ``report.md`` are built from ALL trace lines
  (deduplicated to the last record per ``(scenario_id, arm, sample_index)``
  and stably sorted), honestly recording ``resumed`` and
  ``total_trace_lines``;
- ``--concurrency`` (CLI default 3) dispatches independent
  ``(scenario, arm, sample)`` units over a bounded ``ThreadPoolExecutor``;
  the deterministic ``instinctive`` baseline and ``rooster_full`` planner
  solution are computed once per scenario up front and reused, and any
  explicitly registered legacy ``LLMClosedLoopArm`` round order stays strictly
  serial.
"""
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.contracts.time import dt, stamp
from app.evaluation import DUTY_EVENT_KINDS, evaluate_sleep_plan, simulate_instinctive_schedule

from .version import HARNESS_VERSION
from .arms import (FAILURE_GATE, FAILURE_PROVIDER_ERROR, GLOBAL_REGISTRY, ArmRegistry,
                   ArmRequest, ArmRunResult, InstinctiveArm, RoosterFullArm, RoundRecord,
                   default_registry, round_attempts)
from .extractor import canonical_bytes
from .fixtures import Scenario, load_scenarios
from .provider import MockLLMProvider, MiniMaxChatProvider, ProviderError

TRACE_SCHEMA_VERSION = 'rooster-eval-trace-v1'
REPORT_SCHEMA_VERSION = 'rooster-eval-ablation-report-v1'
PROGRESS_SCHEMA_VERSION = 'rooster-eval-progress-v1'

DEFAULT_ARMS = ('instinctive', 'vanilla_llm', 'rooster_full')
DEFAULT_SAMPLES = 3

#: Artifacts erased by ``--overwrite`` (Issue #27 output-directory protection).
TRACE_OUTPUT_FILES = ('traces.jsonl', 'progress.json', 'report.json', 'report.md')

#: The experiment fingerprint fields validated against historical traces on
#: ``--resume`` (persisted per line under ``run`` / ``run.config`` /
#: ``run.fingerprints``). A mismatch refuses to mix incompatible runs.
RESUME_FINGERPRINT_FIELDS = ('mode', 'provider', 'model', 'max_rounds',
                             'tail_trigger_minutes', 'fixture_sha256')

#: Duty kinds considered by the Issue #24 fragment counter (same
#: Layer 2 ``DUTY_EVENT_KINDS`` vocabulary, including ``commute``;
#: diagnostic only).
FRAGMENT_DUTY_KINDS = DUTY_EVENT_KINDS
FRAGMENT_MIN_HOURS = 1.0
FRAGMENT_MAX_HOURS = 1.7
FRAGMENT_GAP_MINUTES = 15.0


class EvaluationCache:
    """Deterministic Layer 2 evaluations keyed by plan content + view.

    Thread-safe: concurrent ``(scenario, arm, sample)`` units may share one
    cache, so the check-then-compute path is guarded by a lock (Issue #27).
    """

    def __init__(self, snapshot, reference_time_utc):
        self._snapshot = snapshot
        self._t0 = reference_time_utc
        self._cache = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(blocks, horizon_hours, realized):
        return canonical_bytes(blocks), float(horizon_hours), bool(realized)

    def evaluate(self, blocks, *, horizon_hours, realized=False):
        key = self._key(blocks, horizon_hours, realized)
        with self._lock:
            if key not in self._cache:
                self._cache[key] = evaluate_sleep_plan(
                    deepcopy(self._snapshot), deepcopy(blocks), reference_time_utc=self._t0,
                    horizon_hours=horizon_hours, realized_sensitivity=realized)
            return self._cache[key]


class HarnessTools:
    """The Layer 1/2 seam handed to closed-loop arms (evaluate + compare)."""

    def __init__(self, cache: EvaluationCache, horizon_hours: float):
        self._cache = cache
        self._horizon = horizon_hours

    def evaluate(self, blocks):
        return self._cache.evaluate(blocks, horizon_hours=self._horizon)

    def compare(self, baseline_report, candidate_report):
        from app.evaluation import compare_sleep_plans
        return compare_sleep_plans(baseline_report, candidate_report)

    def diagnostics(self, report) -> dict:
        from .arms import evaluation_feedback
        return evaluation_feedback(report)

    def comparison(self, comparison) -> dict:
        return comparison.to_dict()


def metrics_summary(report) -> dict:
    """The comparable core metrics of one Layer 2 report (planned view)."""
    quality = report.waking_quality
    curve = report.recovery_curve
    return {'w_eff': quality.w_eff,
            'd_bar_end': curve.d_bar_end,
            'd_instant_end': curve.d_instant_end,
            'supra_exceedance_hours': quality.supra_exceedance_hours,
            'supra_auc_ms_hours': quality.supra_auc_ms_hours,
            'pvt_mean_rt_ms': quality.pvt_mean_rt_ms,
            'pvt_p95_rt_ms': quality.pvt_p95_rt_ms,
            'non_duty_awake_hours': quality.non_duty_awake_hours,
            'habit_deviation_hours': quality.habit_deviation_hours,
            'cpd_mean_hours': report.circadian_alignment.mean_cpd_hours,
            'reserve_score_end': curve.reserve_score[-1],
            'gate_passed': report.validity_gate.passed}


def realized_metrics_summary(realized) -> dict:
    """Core metrics from the realized-sleep sensitivity view."""
    quality = realized.waking_quality
    curve = realized.recovery_curve
    return {'w_eff': quality.w_eff,
            'd_bar_end': curve.d_bar_end,
            'supra_exceedance_hours': quality.supra_exceedance_hours,
            'supra_auc_ms_hours': quality.supra_auc_ms_hours,
            'pvt_mean_rt_ms': quality.pvt_mean_rt_ms,
            'pvt_p95_rt_ms': quality.pvt_p95_rt_ms,
            'cpd_mean_hours': realized.circadian_alignment.mean_cpd_hours,
            'reserve_score_end': curve.reserve_score[-1]}


def count_duty_adjacent_fragments(blocks, duty_events) -> list[dict]:
    """Issue #24 diagnostic counter (pure statistics, never a gate rule).

    Counts main-sleep blocks of ``1.0-1.7 h`` (inclusive boundaries, i.e.
    60-102 min) whose wake lies ``< 15 min`` before the start of the next
    Duty span. Overlapping blocks (wake after duty start) do not count: the
    wake must precede the duty.
    """
    duty_starts = sorted(dt(event['start_utc']) for event in duty_events
                         if event.get('kind') in FRAGMENT_DUTY_KINDS)
    fragments = []
    for block in blocks or []:
        start, end = dt(block['start_utc']), dt(block['end_utc'])
        planned_hours = (end - start).total_seconds() / 3600.0
        if not (FRAGMENT_MIN_HOURS - 1e-9 <= planned_hours <= FRAGMENT_MAX_HOURS + 1e-9):
            continue
        following = [instant for instant in duty_starts if instant >= end]
        if not following:
            continue
        next_duty = following[0]
        gap_minutes = (next_duty - end).total_seconds() / 60.0
        if gap_minutes < FRAGMENT_GAP_MINUTES:
            fragments.append({'block_id': block.get('id'),
                              'start_utc': stamp(start), 'end_utc': stamp(end),
                              'planned_hours': planned_hours,
                              'next_duty_start_utc': stamp(next_duty),
                              'gap_minutes': gap_minutes})
    return fragments


@dataclass
class SampleRecord:
    """One (scenario, arm, sample) run with all evaluation views attached."""
    scenario_id: str
    arm: str
    sample_index: int
    reference_time_utc: str = ''
    rounds: list = field(default_factory=list)
    native_blocks: list = field(default_factory=list)
    native_valid: bool = False
    failure_kind: str | None = None
    failure_reasons: list = field(default_factory=list)
    used_fallback: bool = False
    evaluated_blocks: list = field(default_factory=list)
    metrics_120: dict = field(default_factory=dict)
    report_120_full: dict | None = None
    realized_metrics_120: dict | None = None
    realized_120_full: dict | None = None
    tail_blocks: list = field(default_factory=list)
    tail_failure_kind: str | None = None
    report_144_gate_passed: bool | None = None
    metrics_144: dict | None = None
    report_144_full: dict | None = None
    fragment_events: list = field(default_factory=list)
    usage_totals: dict | None = None
    latency_totals_ms: int | None = None


@dataclass
class RunConfig:
    mode: str = 'mock'                    # 'mock' | 'live'
    arms: tuple = DEFAULT_ARMS
    samples: int = DEFAULT_SAMPLES
    max_rounds: int = 3
    model: str | None = None
    fixture_dir: str | None = None
    scenario_ids: tuple | None = None
    tail_trigger_minutes: float = 30.0
    registry: ArmRegistry | None = None
    # Issue #27 resilience knobs. ``output_dir`` switches the runner into the
    # streaming mode described in the module docstring; the CLI ``run``
    # subcommand always sets it. ``concurrency`` defaults to 1 (strictly
    # serial) for the in-memory API; the CLI ``--concurrency`` flag defaults
    # to 3 per the Issue #27 spec.
    output_dir: str | None = None
    resume: bool = False
    overwrite: bool = False
    skip_provider_errors: bool = False
    concurrency: int = 1
    allow_commit_mismatch: bool = False


def git_fingerprint() -> dict:
    """Best-effort git provenance for traces and reports."""
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                text=True, check=True, timeout=15).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain'], capture_output=True,
                                    text=True, check=True, timeout=15).stdout.strip())
    except Exception:                                        # pragma: no cover
        commit, dirty = 'unknown', None
    return {'git_commit': commit, 'git_dirty': dirty}


def _totals(records_rounds):
    """Aggregate multi-round usage/latency with the unknown-preserved contract.

    A usage field stays ``None`` in the total when ANY round reports it as
    ``None``/missing (or carries no usage dict at all) -- a partial sum of
    known rounds must never masquerade as the exact total. Numbers accumulate
    only when every round reports the field numerically.
    """
    fields = ('prompt_tokens', 'completion_tokens', 'total_tokens')
    sums = {field: 0 for field in fields}
    known = {field: True for field in fields}
    seen_usage = False
    latency = 0
    seen_latency = False
    for record in records_rounds:
        row = record.to_dict() if hasattr(record, 'to_dict') else record
        round_usage = row.get('usage')
        if round_usage is not None:
            seen_usage = True
        if isinstance(round_usage, dict):
            for field_name in fields:
                value = round_usage.get(field_name)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    sums[field_name] += value
                else:
                    known[field_name] = False
        else:
            # A round without any usage dict leaves every field unknown.
            for field_name in fields:
                known[field_name] = False
        round_latency = row.get('latency_ms')
        if isinstance(round_latency, (int, float)) and not isinstance(round_latency, bool):
            latency += round_latency
            seen_latency = True
    usage = None
    if seen_usage:
        usage = {field_name: (sums[field_name] if known[field_name] else None)
                 for field_name in fields}
    return usage, (latency if seen_latency else None)


# ---------------------------------------------------------------------------
# Issue #27: streaming output sink (traces.jsonl + progress.json + stderr)
# ---------------------------------------------------------------------------

def _record_status(record) -> str:
    """Progress status of one sample record: the real model outcome, never a retry label."""
    if record.native_valid:
        return 'passed'
    return record.failure_kind or FAILURE_GATE


def _line_status(line: dict) -> str:
    final = line.get('final') or {}
    if final.get('native_valid'):
        return 'passed'
    return final.get('failure_kind') or FAILURE_GATE


def _format_duration(seconds: float) -> str:
    return f'{max(0.0, seconds):.1f}s'


def _format_elapsed(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f'{hours}h{minutes:02d}m{secs:02d}s'
    return f'{minutes}m{secs:02d}s'


def _progress_message(index: int, total: int, record, duration_seconds: float,
                      elapsed_seconds: float) -> str:
    result = 'pass' if record.native_valid else (record.failure_kind or FAILURE_GATE)
    return (f'[{index}/{total}] {record.scenario_id} | {record.arm} | '
            f's={record.sample_index} | {result} '
            f'(rounds={len(record.rounds)}, {_format_duration(duration_seconds)}) | '
            f'elapsed={_format_elapsed(elapsed_seconds)}')


class _OutputSink:
    """Locked streaming outputs for one run directory.

    - ``traces.jsonl``: one atomic append per completed sample (thread lock,
      ``flush()`` + ``os.fsync()``), never rewritten;
    - ``progress.json``: atomically rewritten (temp file + ``flush()`` +
      ``os.fsync()`` + ``os.replace``) after every completed sample and once
      after resume initialization;
    - stderr: one flushed progress line per completed sample, lock-guarded
      against interleaving.
    """

    def __init__(self, out_dir: Path, *, total: int, resumed: bool,
                 preload: dict, start_monotonic: float):
        self._out_dir = out_dir
        self._total = total
        self._resumed = resumed
        self._start = start_monotonic
        self._trace_lock = threading.Lock()
        self._progress_lock = threading.Lock()
        self._stderr_lock = threading.Lock()
        self._status: dict = dict(preload)
        self._trace_path = out_dir / 'traces.jsonl'
        self._handle = self._trace_path.open('a', encoding='utf-8', newline='\n')
        self._write_progress_locked()

    def append_trace(self, line: dict) -> None:
        payload = json.dumps(line, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False) + '\n'
        with self._trace_lock:
            self._handle.write(payload)
            self._handle.flush()
            os.fsync(self._handle.fileno())

    def complete(self, record, line: dict, duration_seconds: float) -> None:
        self.append_trace(line)
        unit = (record.scenario_id, record.arm, record.sample_index)
        with self._progress_lock:
            self._status[unit] = _record_status(record)
            self._write_progress_locked()
            completed = len(self._status)     # snapshot under the lock: no [k/total] gaps
        message = _progress_message(completed, self._total, record,
                                    duration_seconds, time.monotonic() - self._start)
        with self._stderr_lock:
            print(message, file=sys.stderr, flush=True)

    def log_failure(self, unit: tuple, exc: Exception) -> None:
        """One flushed stderr line per failed unit, lock-guarded against interleaving.

        Failed units never reach :meth:`complete`, so their exceptions would
        otherwise be invisible when a sibling failure is re-raised; every
        failure is summarized here before the run aborts.
        """
        scenario_id, arm, sample_index = unit
        message = (f'unit {scenario_id} | {arm} | s={sample_index} failed: '
                   f'{type(exc).__name__}: {exc}')
        with self._stderr_lock:
            print(message, file=sys.stderr, flush=True)

    def _write_progress_locked(self) -> None:
        by_arm: dict = {}
        by_scenario: dict = {}
        counts = {'passed': 0, 'gate_failure': 0, 'schema_error': 0, 'provider_error': 0}
        for (scenario_id, arm, _sample), status in self._status.items():
            by_arm[arm] = by_arm.get(arm, 0) + 1
            by_scenario[scenario_id] = by_scenario.get(scenario_id, 0) + 1
            counts[status] = counts.get(status, 0) + 1
        payload = {
            'schema_version': PROGRESS_SCHEMA_VERSION,
            'completed': len(self._status),
            'total': self._total,
            'by_arm': by_arm,
            'by_scenario': by_scenario,
            'status_counts': counts,
            'elapsed_seconds': round(max(0.0, time.monotonic() - self._start), 3),
            'resumed': self._resumed,
            'updated_at': stamp(datetime.now(timezone.utc)),
        }
        tmp_path = self._out_dir / 'progress.json.tmp'
        with tmp_path.open('wb') as handle:
            handle.write(canonical_bytes(payload) + b'\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self._out_dir / 'progress.json')

    def close(self) -> None:
        with self._trace_lock:
            try:
                self._handle.flush()
                os.fsync(self._handle.fileno())
            finally:
                self._handle.close()


# ---------------------------------------------------------------------------
# Issue #27: output-directory protection, resume state and fingerprint checks
# ---------------------------------------------------------------------------

def _prepare_output_dir(out_dir: Path, *, resume: bool, overwrite: bool) -> bool:
    """Enforce the output-directory protection contract; returns True to resume.

    - ``--overwrite`` erases ``traces.jsonl`` / ``progress.json`` /
      ``report.json`` / ``report.md`` and starts over;
    - resuming over an absent/empty ``traces.jsonl`` is a fresh start;
    - anything else refuses to clobber a non-empty ``traces.jsonl``.
    """
    trace_path = out_dir / 'traces.jsonl'
    if overwrite:
        for name in TRACE_OUTPUT_FILES:
            artifact = out_dir / name
            if artifact.exists():
                artifact.unlink()
        return False
    has_records = trace_path.exists() and trace_path.stat().st_size > 0
    if resume:
        return has_records                 # nothing recorded yet: behave as a fresh start
    if has_records:
        raise ValueError(
            f'refusing to overwrite existing non-empty {trace_path}: pass --resume to '
            'continue this experiment or --overwrite to erase it and start over')
    return False


def read_trace_lines(path) -> list[dict]:
    """Read a ``traces.jsonl`` into record dicts.

    Pure blank lines carry no records and are skipped; any other line that is
    not a JSON object is an error carrying its 1-based line number -- silent
    data loss is never acceptable (Issue #27).
    """
    path = Path(path)
    lines = []
    with path.open('r', encoding='utf-8') as handle:
        for number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                line = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path.name}:{number}: corrupt trace line '
                                 f'(invalid JSON: {exc}); refusing silent data loss') from None
            if not isinstance(line, dict):
                raise ValueError(f'{path.name}:{number}: trace line must be a JSON object, '
                                 f'found {type(line).__name__}')
            lines.append(line)
    return lines


def _record_from_trace(line: dict) -> SampleRecord:
    """Rebuild a report-ready SampleRecord from one persisted trace line.

    Restores exactly the fields the report views consume (plus their full-
    outputs passthroughs). Missing/unknown fields fall back to the same
    defaults as fresh records, so baseline traces without the new optional
    fields read without error and without losing any recorded field.
    """
    final = line.get('final') or {}
    tail = line.get('tail') or {}
    return SampleRecord(
        scenario_id=line.get('scenario_id', ''), arm=line.get('arm', ''),
        sample_index=line.get('sample_index', 0),
        reference_time_utc=line.get('reference_time_utc', ''),
        rounds=list(line.get('rounds') or []),
        native_blocks=list(final.get('native_blocks') or []),
        native_valid=bool(final.get('native_valid')),
        failure_kind=final.get('failure_kind'),
        failure_reasons=list(final.get('failure_reasons') or []),
        used_fallback=bool(final.get('used_fallback')),
        evaluated_blocks=list(final.get('evaluated_blocks') or []),
        metrics_120=line.get('evaluation_120h_metrics') or {},
        report_120_full=line.get('evaluation_120h'),
        realized_metrics_120=line.get('realized_120h_metrics'),
        realized_120_full=line.get('realized_120h'),
        tail_blocks=list(tail.get('blocks') or []),
        tail_failure_kind=tail.get('failure_kind'),
        report_144_gate_passed=line.get('evaluation_144h_gate_passed'),
        metrics_144=line.get('evaluation_144h_metrics'),
        report_144_full=line.get('evaluation_144h'),
        fragment_events=list(line.get('fragments') or []),
        usage_totals=line.get('usage_totals'),
        latency_totals_ms=line.get('latency_totals_ms'))


def _expected_resume_fingerprint(config: RunConfig, provider, fingerprints: dict,
                                 scenario_id: str) -> dict:
    return {'mode': config.mode,
            'provider': provider.name,
            'model': getattr(provider, 'model', None),
            'max_rounds': config.max_rounds,
            'tail_trigger_minutes': config.tail_trigger_minutes,
            'fixture_sha256': fingerprints['fixture_sha256'].get(scenario_id)}


def _line_resume_fingerprint(line: dict, scenario_id: str) -> dict:
    run = line.get('run') or {}
    run_config = run.get('config') or {}
    run_fingerprints = run.get('fingerprints') or {}
    fixture_sha = run_fingerprints.get('fixture_sha256')
    if isinstance(fixture_sha, dict):
        fixture_sha = fixture_sha.get(scenario_id)
    return {'mode': run.get('mode'), 'provider': run.get('provider'),
            'model': run.get('model'), 'max_rounds': run_config.get('max_rounds'),
            'tail_trigger_minutes': run_config.get('tail_trigger_minutes'),
            'fixture_sha256': fixture_sha}


def _summarize_commits(commits) -> str:
    """Sorting-safe display for a set of observed ``git_commit`` values.

    Historical lines may legitimately lack ``run.fingerprints.git_commit``
    (recorded here as ``None``); mixing such lines with string commits must
    never crash ``sorted()`` with a ``TypeError``. Missing values are
    rendered as explicit ``<missing>`` markers alongside the repr'd commits.
    """
    known = sorted(commit for commit in commits if isinstance(commit, str) and commit)
    missing = sum(1 for commit in commits if not (isinstance(commit, str) and commit))
    parts = [repr(commit) for commit in known]
    parts.extend(['<missing>'] * missing)
    return '[' + ', '.join(parts) + ']'


def _validate_resume(config: RunConfig, provider, fingerprints: dict, units: list,
                     historical_lines: list[dict], trace_path: Path) -> dict:
    """Validate historical traces against this run and classify finished units.

    Fingerprint fields (mode, provider, model, max_rounds,
    tail_trigger_minutes, fixture_sha256) must match on every historical line
    of a planned unit. ``git_commit`` must match too unless
    ``--allow-commit-mismatch`` was passed (a stderr warning plus a
    ``commit_mismatch_allowed`` marker in the report then document the
    mismatch). Units whose latest record is a real model output
    (``gate_passed`` / ``gate_failure`` / ``schema_error`` / ...) are skipped;
    units whose latest record is ``provider_error`` are re-run by default,
    or skipped with ``--skip-provider-errors``.
    """
    planned = set(units)
    latest: dict = {}
    observed_commits = {fingerprints['git_commit']}
    mismatched_commits = set()
    trace_name = trace_path.name
    for number, line in enumerate(historical_lines, start=1):
        if not all(key in line for key in ('scenario_id', 'arm', 'sample_index')):
            raise ValueError(f'{trace_name}:{number}: trace line is missing the '
                             'scenario_id/arm/sample_index identity fields')
        unit = (line['scenario_id'], line['arm'], line['sample_index'])
        if unit not in planned:
            continue                        # outside this run's plan: not validated, not reported
        final = line.get('final')
        if not isinstance(final, dict) or not isinstance(final.get('native_valid'), bool):
            raise ValueError(f'{trace_name}:{number}: trace line has no complete "final" '
                             'record; refusing to treat it as a finished sample')
        expected = _expected_resume_fingerprint(config, provider, fingerprints,
                                                line['scenario_id'])
        found = _line_resume_fingerprint(line, line['scenario_id'])
        for field_name in RESUME_FINGERPRINT_FIELDS:
            if found.get(field_name) != expected[field_name]:
                raise ValueError(
                    f'{trace_name}:{number}: resume fingerprint mismatch on field '
                    f"'{field_name}': expected {expected[field_name]!r}, found "
                    f'{found.get(field_name)!r}; refusing to mix incompatible experiment '
                    'runs (--overwrite starts a fresh experiment)')
        commit = (line.get('run') or {}).get('fingerprints', {}).get('git_commit')
        observed_commits.add(commit)
        if commit != fingerprints['git_commit']:
            mismatched_commits.add(commit)
        latest[unit] = line
    if mismatched_commits:
        summary = _summarize_commits(mismatched_commits)
        if not config.allow_commit_mismatch:
            raise ValueError(
                f'{trace_name}: resume git commit mismatch: traces were written under '
                f"{summary} while the current commit is "
                f"{fingerprints['git_commit']!r}; pass --allow-commit-mismatch to proceed")
        print(f'WARNING: --allow-commit-mismatch: resuming traces written under git '
              f'commit(s) {summary} while the current commit is '
              f"{fingerprints['git_commit']!r}; the mismatch is recorded in report.json",
              file=sys.stderr, flush=True)
    skip = {}
    rerun = 0
    for unit, line in latest.items():
        kind = (line.get('final') or {}).get('failure_kind')
        if kind == FAILURE_PROVIDER_ERROR and not config.skip_provider_errors:
            rerun += 1                      # retry the transport failure, keep the audit line
            continue
        skip[unit] = line
    return {'skip': skip, 'rerun_count': rerun, 'latest_count': len(latest),
            'observed_git_commits': sorted(commit for commit in observed_commits
                                           if isinstance(commit, str) and commit),
            'commit_mismatch_allowed': bool(mismatched_commits
                                            and config.allow_commit_mismatch)}


def run_ablation(config: RunConfig) -> dict:
    """Execute the full ablation; returns records + trace lines + metadata.

    With ``config.output_dir`` set, completed samples stream to
    ``<output_dir>/traces.jsonl`` (atomic append + fsync), ``progress.json``
    is atomically maintained, and the final ``report.json`` / ``report.md``
    are written after all units finish, deduplicated to the last record per
    ``(scenario_id, arm, sample_index)`` and stably sorted. Without
    ``output_dir`` the legacy in-memory behaviour is kept (records + trace
    lines returned, nothing written).
    """
    if config.mode not in ('mock', 'live'):
        raise ValueError("config.mode must be 'mock' or 'live'")
    if int(config.concurrency) < 1:
        raise ValueError(f'--concurrency must be >= 1 (got {config.concurrency}); '
                         '1 means strictly serial')
    if config.resume and config.overwrite:
        raise ValueError('--resume and --overwrite are mutually exclusive: --overwrite '
                         'erases the previous run, --resume continues it')
    out_dir = Path(config.output_dir) if config.output_dir else None
    resume_requested = False
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        resume_requested = _prepare_output_dir(out_dir, resume=config.resume,
                                               overwrite=config.overwrite)
    scenarios = load_scenarios(config.fixture_dir, config.scenario_ids)
    registry = config.registry if config.registry is not None else GLOBAL_REGISTRY
    for arm_name in config.arms:
        registry.create(arm_name)                    # fail fast on unknown arms
    provider = None
    if config.mode == 'mock':
        provider = MockLLMProvider({scenario.scenario_id: scenario
                                    for scenario in scenarios}, model=config.model)
    else:
        provider = MiniMaxChatProvider(model=config.model)
        if not getattr(provider, 'ready', True):
            raise ProviderError('MINIMAX_API_KEY is not set; refusing to start a live run')
    fingerprints = git_fingerprint()
    fingerprints['fixture_sha256'] = {scenario.scenario_id:
                                      scenario.fixture['fixture_sha256']
                                      for scenario in scenarios}

    units: list[tuple[str, str, int]] = []
    for scenario in scenarios:
        for arm_name in config.arms:
            for sample_index in range(config.samples):
                units.append((scenario.scenario_id, arm_name, sample_index))

    resume_state = None
    resumed = False
    if resume_requested:
        historical_lines = read_trace_lines(out_dir / 'traces.jsonl')
        resumed = bool(historical_lines)
        if resumed:
            resume_state = _validate_resume(config, provider, fingerprints, units,
                                            historical_lines, out_dir / 'traces.jsonl')
    skip: dict = (resume_state or {}).get('skip', {})

    scenario_meta = []
    sensitivity = {}
    contexts: dict[str, dict] = {}
    for scenario in scenarios:
        planner_snapshot = scenario.planner_snapshot()
        full_snapshot = scenario.full_snapshot()
        cache_planned = EvaluationCache(planner_snapshot, scenario.reference_time_utc)
        cache_full = EvaluationCache(full_snapshot, scenario.reference_time_utc)
        tools = HarnessTools(cache_planned, scenario.horizon_hours)

        fallback = simulate_instinctive_schedule(
            planner_snapshot, reference_time_utc=scenario.reference_time_utc,
            horizon_hours=scenario.horizon_hours)
        fallback_blocks = list(fallback.sleep_blocks)
        fallback_failure = fallback.failure_kind.value if fallback.failure_kind else None

        tail_start = stamp(dt(scenario.reference_time_utc)
                           + timedelta(hours=scenario.horizon_hours))
        tail = simulate_instinctive_schedule(
            full_snapshot, reference_time_utc=tail_start, horizon_hours=24.0,
            sol_trigger_minutes=config.tail_trigger_minutes)
        tail_blocks = list(tail.sleep_blocks)
        tail_failure = tail.failure_kind.value if tail.failure_kind else None

        arm_sensitivity = {}
        instinctive_arm = InstinctiveArm()
        for trigger in instinctive_arm.sensitivity_triggers:
            if trigger == fallback.sol_trigger_minutes:
                sim = fallback
            else:
                sim = simulate_instinctive_schedule(
                    planner_snapshot, reference_time_utc=scenario.reference_time_utc,
                    horizon_hours=scenario.horizon_hours, sol_trigger_minutes=trigger)
            report = cache_planned.evaluate(list(sim.sleep_blocks),
                                            horizon_hours=scenario.horizon_hours)
            kind = sim.failure_kind.value if sim.failure_kind else None
            arm_sensitivity[f'{trigger:g}'] = {
                'sol_trigger_minutes': trigger, 'block_count': len(sim.sleep_blocks),
                'is_feasible': sim.is_feasible, 'failure_kind': kind,
                'failure_reasons': list(sim.failure_reasons),
                'metrics': metrics_summary(report)}
        sensitivity[scenario.scenario_id] = arm_sensitivity

        scenario_meta.append({
            'scenario_id': scenario.scenario_id,
            'reference_time_utc': scenario.reference_time_utc,
            'route_family': scenario.fixture.get('route_family'),
            'frozen_moment': scenario.fixture.get('frozen_moment'),
            'history_count': len(scenario.history),
            'history_gap_hours_before_t0': scenario.fixture.get('provenance', {}).get(
                'history_gap_hours_before_t0'),
            'duty_count': len(scenario.duties),
            'tail_duty_count': len(scenario.tail_duties),
            'fallback_feasible': fallback.is_feasible,
            'fallback_failure_kind': fallback_failure,
            'fallback_block_count': len(fallback_blocks),
            'tail_block_count': len(tail_blocks),
            'tail_failure_kind': tail_failure,
        })

        # Issue #27: the deterministic instinctive baseline is computed once per
        # scenario, single-threaded, and its ArmRunResult is reused by every
        # sample of every InstinctiveArm-class arm (never re-sampled under
        # --resume: the replicated records are identical, so dedupe is stable).
        # Issue #36 B1: the shared result is constructed directly from the
        # ``fallback`` computed above instead of re-running
        # ``InstinctiveArm.plan`` -- ``plan`` simulates with exactly the same
        # parameters as the fallback call (default SOL trigger 30 min,
        # seed None, planner view, full horizon), so the old second call was
        # pure duplicated work. The constructed record is trace-identical to
        # what ``InstinctiveArm.plan`` returns for the same inputs; custom
        # InstinctiveArm subclasses that override ``plan`` are bypassed for
        # this shared baseline by design.
        shared_results: dict[str, object] = {}
        for arm_name in config.arms:
            arm = registry.create(arm_name)
            if isinstance(arm, InstinctiveArm):
                shared_results[arm_name] = _instinctive_arm_result(arm, scenario, fallback)
            elif type(arm) is RoosterFullArm:
                # The deterministic planner arm is sample-independent: solve
                # once per scenario and replicate across samples (like the
                # Instinctive baseline). Custom subclasses are never shared.
                request = ArmRequest(scenario=scenario, sample_index=0,
                                     max_rounds=config.max_rounds, provider=None)
                shared_results[arm_name] = arm.plan(request, tools)
        contexts[scenario.scenario_id] = {
            'scenario': scenario, 'tools': tools, 'cache_planned': cache_planned,
            'cache_full': cache_full, 'fallback_blocks': fallback_blocks,
            'fallback_failure': fallback_failure, 'tail_blocks': tail_blocks,
            'tail_failure': tail_failure, 'shared_results': shared_results}

    start_monotonic = time.monotonic()
    sink = None
    if out_dir is not None:
        preload = {unit: _line_status(line) for unit, line in skip.items()}
        sink = _OutputSink(out_dir, total=len(units), resumed=resumed, preload=preload,
                           start_monotonic=start_monotonic)
        if resumed:
            pending = [unit for unit in units if unit not in skip]
            print(f"resume: {len(preload)}/{len(units)} samples already complete "
                  f"({len(pending)} pending, {resume_state['rerun_count']} provider_error "
                  're-runs queued)', file=sys.stderr, flush=True)

    def execute_unit(unit):
        scenario_id, arm_name, sample_index = unit
        context = contexts[scenario_id]
        started = time.monotonic()
        if arm_name in context['shared_results']:
            result = context['shared_results'][arm_name]
        else:
            arm = registry.create(arm_name)
            request = ArmRequest(scenario=context['scenario'], sample_index=sample_index,
                                 max_rounds=config.max_rounds, provider=provider)
            result = arm.plan(request, context['tools'])
        record = _finalize(context['scenario'], arm_name, sample_index, result,
                           context['cache_planned'], context['cache_full'],
                           context['fallback_blocks'], context['fallback_failure'],
                           context['tail_blocks'], context['tail_failure'])
        line = _trace_line(record, config, provider, fingerprints)
        if sink is not None:
            sink.complete(record, line, time.monotonic() - started)
        return unit, record, line

    pending_units = [unit for unit in units if unit not in skip]
    results_by_unit: dict = {}
    try:
        if int(config.concurrency) == 1:
            for unit in pending_units:
                results_by_unit[unit] = execute_unit(unit)
        else:
            with ThreadPoolExecutor(max_workers=int(config.concurrency)) as pool:
                futures = {pool.submit(execute_unit, unit): unit for unit in pending_units}
                first_error = None
                for future in as_completed(futures):
                    unit = futures[future]
                    try:
                        unit, record, line = future.result()
                    except Exception as exc:            # noqa: BLE001 - re-raised below
                        # The first error is re-raised after the pool drains, but
                        # every sibling failure stays visible on stderr (R1 review:
                        # no exception may vanish silently).
                        first_error = first_error or exc
                        if sink is not None:
                            sink.log_failure(unit, exc)
                        else:
                            print(f'unit {unit} failed: {type(exc).__name__}: {exc}',
                                  file=sys.stderr, flush=True)
                        continue
                    results_by_unit[unit] = (unit, record, line)
                if first_error is not None:
                    raise first_error
    finally:
        if sink is not None:
            sink.close()

    if out_dir is None:
        # Legacy in-memory contract: one record and one trace line per unit,
        # stably sorted by (scenario_id, arm, sample_index).
        missing = [unit for unit in units if unit not in results_by_unit]
        if missing:
            raise RuntimeError(f'{len(missing)} planned units produced no record: '
                               f'{missing[:3]}')
        records = [results_by_unit[unit][1] for unit in sorted(units)]
        trace_lines = [results_by_unit[unit][2] for unit in sorted(units)]
        bundle = {'records': records, 'trace_lines': trace_lines,
                  'scenarios': scenario_meta, 'sensitivity': sensitivity,
                  'config': _config_dict(config), 'fingerprints': fingerprints,
                  'provider': provider.name, 'model': getattr(provider, 'model', None),
                  'harness_version': HARNESS_VERSION, 'resumed': False,
                  'total_trace_lines': len(trace_lines), 'commit_mismatch_allowed': False,
                  'observed_git_commits': None}
        return bundle

    # Streaming contract: rebuild report records from ALL trace lines
    # (historical + this run), deduplicated to the LAST record per unit.
    all_lines = read_trace_lines(out_dir / 'traces.jsonl')
    latest: dict = {}
    for line in all_lines:
        latest[(line['scenario_id'], line['arm'], line['sample_index'])] = line
    missing = [unit for unit in units if unit not in latest]
    if missing:
        raise RuntimeError(f'{len(missing)} planned units have no trace record after '
                           f'the run (first missing: {missing[:3]})')
    records = [_record_from_trace(latest[unit]) for unit in sorted(units)]
    trace_lines = [results_by_unit[unit][2] for unit in pending_units
                   if unit in results_by_unit]
    from .reports import build_report, render_markdown
    bundle = {'records': records, 'trace_lines': trace_lines,
              'scenarios': scenario_meta, 'sensitivity': sensitivity,
              'config': _config_dict(config), 'fingerprints': fingerprints,
              'provider': provider.name, 'model': getattr(provider, 'model', None),
              'harness_version': HARNESS_VERSION, 'streamed': True,
              'resumed': resumed, 'total_trace_lines': len(all_lines),
              'commit_mismatch_allowed': (resume_state or {}).get('commit_mismatch_allowed',
                                                                  False),
              'observed_git_commits': (resume_state or {}).get('observed_git_commits')}
    report = build_report(bundle)
    report_path = out_dir / 'report.json'
    report_path.write_bytes(canonical_bytes(report) + b'\n')
    markdown_path = out_dir / 'report.md'
    markdown_path.write_text(render_markdown(report), encoding='utf-8', newline='\n')
    bundle['report'] = report
    bundle['output'] = {'trace_path': out_dir / 'traces.jsonl',
                        'report_path': report_path, 'markdown_path': markdown_path}
    return bundle


def _instinctive_arm_result(arm, scenario, fallback) -> ArmRunResult:
    """The shared InstinctiveArm baseline record, built from the scenario's
    ``fallback`` simulation (Issue #36 B1).

    ``InstinctiveArm.plan`` produces exactly this result for the same inputs
    (default SOL trigger, no seed, planner view, full horizon): the
    ``fallback`` object computed once per scenario in ``run_ablation`` is
    byte-identical, so reusing it removes the duplicated simulation without
    any semantic change. Arm-level failure vocabulary is reused verbatim.
    """
    failure_kind = fallback.failure_kind.value if fallback.failure_kind else None
    return ArmRunResult(
        arm=arm.name,
        rounds=[RoundRecord(
            round_index=0, kind='generator', messages=None, raw_output=None,
            parsed_blocks=list(fallback.sleep_blocks) or None, parse_error=None,
            tool_calls=[{'name': 'simulate_instinctive_schedule',
                         'arguments': {'sol_trigger_minutes': fallback.sol_trigger_minutes,
                                       'seed': fallback.seed,
                                       'horizon_hours': scenario.horizon_hours},
                         'result': {'blocks': list(fallback.sleep_blocks),
                                    'is_feasible': fallback.is_feasible,
                                    'failure_kind': failure_kind,
                                    'failure_reasons': list(fallback.failure_reasons)}}],
            usage=None, latency_ms=None, model=None)],
        final_blocks=list(fallback.sleep_blocks), final_round_index=0,
        failure_kind=failure_kind, failure_reasons=list(fallback.failure_reasons))


def _finalize(scenario: Scenario, arm_name: str, sample_index: int, result,
              cache_planned: EvaluationCache, cache_full: EvaluationCache,
              fallback_blocks, fallback_failure, tail_blocks, tail_failure) -> SampleRecord:
    rounds = [record.to_dict() for record in result.rounds]
    usage, latency = _totals(result.rounds)
    native_blocks = list(result.final_blocks or [])
    if result.failure_kind is not None:
        native_valid = False
        failure_kind = result.failure_kind
        failure_reasons = list(result.failure_reasons)
    else:
        try:
            report = cache_planned.evaluate(native_blocks,
                                            horizon_hours=scenario.horizon_hours)
        except ValueError:
            # Structurally invalid plan input (outside the horizon, overlapping
            # blocks, malformed instants): an honest gate failure, never a crash.
            native_valid = False
            failure_kind = FAILURE_GATE
            failure_reasons = ['invalid_plan_input']
        else:
            native_valid = bool(report.validity_gate.passed)
            failure_kind = None if native_valid else FAILURE_GATE
            failure_reasons = sorted({reason.code for reason in report.validity_gate.failure_reasons}) \
                if not native_valid else []
    if not native_valid and not failure_reasons and native_blocks:
        # Arm-level gate failure without codes (e.g. a closed loop that never
        # passed): derive the structured breakdown from the Layer 2 evaluation
        # so View 1 never reports an empty failure split for a failing plan.
        try:
            report = cache_planned.evaluate(native_blocks,
                                            horizon_hours=scenario.horizon_hours)
        except ValueError:
            failure_reasons = ['invalid_plan_input']
        else:
            failure_reasons = sorted({reason.code
                                      for reason in report.validity_gate.failure_reasons})
    used_fallback = not native_valid
    evaluated_blocks = list(fallback_blocks) if used_fallback else native_blocks
    evaluated_report = cache_planned.evaluate(evaluated_blocks,
                                              horizon_hours=scenario.horizon_hours,
                                              realized=True)
    metrics_120 = metrics_summary(evaluated_report)
    realized_metrics = (realized_metrics_summary(evaluated_report.realized_sensitivity)
                        if evaluated_report.realized_sensitivity is not None else None)
    combined_144 = list(evaluated_blocks) + list(tail_blocks)
    report_144 = cache_full.evaluate(combined_144, horizon_hours=scenario.horizon_hours + 24.0)
    native_fragments = count_duty_adjacent_fragments(
        native_blocks, list(scenario.duties) + list(scenario.tail_duties))
    realized = evaluated_report.realized_sensitivity
    return SampleRecord(
        scenario_id=scenario.scenario_id, arm=arm_name, sample_index=sample_index,
        reference_time_utc=scenario.reference_time_utc,
        rounds=rounds, native_blocks=native_blocks, native_valid=native_valid,
        failure_kind=failure_kind, failure_reasons=failure_reasons,
        used_fallback=used_fallback, evaluated_blocks=evaluated_blocks,
        metrics_120=metrics_120, report_120_full=evaluated_report.to_dict(),
        realized_metrics_120=realized_metrics,
        realized_120_full=realized.to_dict() if realized is not None else None,
        tail_blocks=list(tail_blocks), tail_failure_kind=tail_failure,
        report_144_gate_passed=bool(report_144.validity_gate.passed),
        metrics_144=metrics_summary(report_144), report_144_full=report_144.to_dict(),
        fragment_events=native_fragments, usage_totals=usage,
        latency_totals_ms=latency)


def _config_dict(config: RunConfig) -> dict:
    return {'mode': config.mode, 'arms': list(config.arms), 'samples': config.samples,
            'max_rounds': config.max_rounds, 'model': config.model,
            'fixture_dir': str(config.fixture_dir) if config.fixture_dir else None,
            'scenario_ids': list(config.scenario_ids) if config.scenario_ids else None,
            'tail_trigger_minutes': config.tail_trigger_minutes,
            'concurrency': int(config.concurrency)}


def _trace_line(record: SampleRecord, config: RunConfig, provider, fingerprints) -> dict:
    return {
        'schema_version': TRACE_SCHEMA_VERSION,
        'harness_version': HARNESS_VERSION,
        'run': {'mode': config.mode, 'provider': provider.name,
                'model': getattr(provider, 'model', None),
                'config': _config_dict(config), 'fingerprints': fingerprints},
        'wall_clock_utc': stamp(datetime.now(timezone.utc)),
        'scenario_id': record.scenario_id,
        'arm': record.arm,
        'sample_index': record.sample_index,
        'reference_time_utc': record.reference_time_utc,
        'rounds': record.rounds,
        'final': {'native_blocks': record.native_blocks,
                  'native_valid': record.native_valid,
                  'failure_kind': record.failure_kind,
                  'failure_reasons': record.failure_reasons,
                  'used_fallback': record.used_fallback,
                  'evaluated_blocks': record.evaluated_blocks},
        'tail': {'blocks': record.tail_blocks, 'failure_kind': record.tail_failure_kind},
        'evaluation_120h': record.report_120_full,
        'evaluation_120h_metrics': record.metrics_120,
        'realized_120h': record.realized_120_full,
        'realized_120h_metrics': record.realized_metrics_120,
        'evaluation_144h': record.report_144_full,
        'evaluation_144h_gate_passed': record.report_144_gate_passed,
        'evaluation_144h_metrics': record.metrics_144,
        'fragments': record.fragment_events,
        'usage_totals': record.usage_totals,
        'latency_totals_ms': record.latency_totals_ms,
    }


def write_outputs(bundle: dict, output_dir) -> dict:
    """Write ``traces.jsonl``, ``report.json`` and ``report.md``.

    Only for bundles produced by the legacy in-memory ``run_ablation``
    (``output_dir=None``): streaming bundles already have their traces.jsonl
    on disk as an append-only audit log and refuse a rewrite that would drop
    historical lines (Issue #27).
    """
    if bundle.get('streamed'):
        raise ValueError('refusing to rewrite traces.jsonl from a streaming/resumed run '
                         'bundle: the append-only trace file is already on disk')
    from .reports import build_report, render_markdown
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = build_report(bundle)
    trace_path = out / 'traces.jsonl'
    with trace_path.open('w', encoding='utf-8', newline='\n') as handle:
        for line in bundle['trace_lines']:
            handle.write(json.dumps(line, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False) + '\n')
    report_path = out / 'report.json'
    report_path.write_bytes(canonical_bytes(report) + b'\n')
    markdown_path = out / 'report.md'
    markdown_path.write_text(render_markdown(report), encoding='utf-8', newline='\n')
    return {'trace_path': trace_path, 'report_path': report_path,
            'markdown_path': markdown_path, 'report': report}
