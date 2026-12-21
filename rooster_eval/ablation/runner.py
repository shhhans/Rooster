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
"""
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess

from app.contracts.time import dt, stamp
from app.evaluation import evaluate_sleep_plan, simulate_instinctive_schedule

from .version import HARNESS_VERSION
from .arms import (FAILURE_GATE, GLOBAL_REGISTRY, ArmRegistry, ArmRequest,
                   InstinctiveArm, default_registry)
from .extractor import canonical_bytes
from .fixtures import Scenario, load_scenarios
from .provider import MockLLMProvider, MiniMaxChatProvider, ProviderError

TRACE_SCHEMA_VERSION = 'rooster-eval-trace-v1'
REPORT_SCHEMA_VERSION = 'rooster-eval-ablation-report-v1'

DEFAULT_ARMS = ('instinctive', 'vanilla_llm', 'rooster_full')
DEFAULT_SAMPLES = 3

#: Duty kinds considered by the Issue #24 fragment counter (matches the
#: Layer 2 ``DUTY_EVENT_KINDS`` vocabulary; diagnostic only).
FRAGMENT_DUTY_KINDS = ('duty', 'flight')
FRAGMENT_MIN_HOURS = 1.0
FRAGMENT_MAX_HOURS = 1.7
FRAGMENT_GAP_MINUTES = 15.0


class EvaluationCache:
    """Deterministic Layer 2 evaluations keyed by plan content + view."""

    def __init__(self, snapshot, reference_time_utc):
        self._snapshot = snapshot
        self._t0 = reference_time_utc
        self._cache = {}

    @staticmethod
    def _key(blocks, horizon_hours, realized):
        return canonical_bytes(blocks), float(horizon_hours), bool(realized)

    def evaluate(self, blocks, *, horizon_hours, realized=False):
        key = self._key(blocks, horizon_hours, realized)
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


def run_ablation(config: RunConfig) -> dict:
    """Execute the full ablation; returns records + trace lines + metadata."""
    if config.mode not in ('mock', 'live'):
        raise ValueError("config.mode must be 'mock' or 'live'")
    scenarios = load_scenarios(config.fixture_dir, config.scenario_ids)
    registry = config.registry if config.registry is not None else GLOBAL_REGISTRY
    for arm_name in config.arms:
        registry.create(arm_name)                    # fail fast on unknown arms
    provider = None
    if config.mode == 'mock':
        provider = MockLLMProvider({scenario.scenario_id: scenario for scenario in scenarios})
    else:
        provider = MiniMaxChatProvider(model=config.model)
        if not getattr(provider, 'ready', True):
            raise ProviderError('MINIMAX_API_KEY is not set; refusing to start a live run')
    records: list[SampleRecord] = []
    trace_lines: list[dict] = []
    scenario_meta = []
    sensitivity = {}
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

        for arm_name in config.arms:
            arm = registry.create(arm_name)
            if isinstance(arm, InstinctiveArm):
                request = ArmRequest(scenario=scenario, sample_index=0,
                                     max_rounds=config.max_rounds, provider=provider)
                result = arm.plan(request, tools)
                for sample_index in range(config.samples):
                    records.append(_finalize(scenario, arm_name, sample_index, result,
                                             cache_planned, cache_full, fallback_blocks,
                                             fallback_failure, tail_blocks, tail_failure))
            else:
                for sample_index in range(config.samples):
                    request = ArmRequest(scenario=scenario, sample_index=sample_index,
                                         max_rounds=config.max_rounds, provider=provider)
                    result = arm.plan(request, tools)
                    records.append(_finalize(scenario, arm_name, sample_index, result,
                                             cache_planned, cache_full, fallback_blocks,
                                             fallback_failure, tail_blocks, tail_failure))
    fingerprints = git_fingerprint()
    fingerprints['fixture_sha256'] = {scenario.scenario_id:
                                      scenario.fixture['fixture_sha256']
                                      for scenario in scenarios}
    for record in records:
        trace_lines.append(_trace_line(record, config, provider, fingerprints))
    return {'records': records, 'trace_lines': trace_lines, 'scenarios': scenario_meta,
            'sensitivity': sensitivity, 'config': _config_dict(config),
            'fingerprints': fingerprints, 'provider': provider.name,
            'model': getattr(provider, 'model', None),
            'harness_version': HARNESS_VERSION}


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
            'tail_trigger_minutes': config.tail_trigger_minutes}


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
    """Write ``traces.jsonl``, ``report.json`` and ``report.md``."""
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
