"""Read-only ``rooster-panel-v1`` exporter (Issue #31, ADR-0004).

Turns frozen Eva scenario fixtures + ablation ``traces.jsonl`` records (or any
future arm's traces, registry-agnostic) into one sanitized, self-contained
JSON View-Model snapshot for the static physiology panel:

- one unified **15-minute grid** per trajectory covering
  ``[Reference Time - 48 h, Reference Time + 120 h]`` plus the optional
  ``[+120 h, +144 h]`` Recovery Tail (``offset_hours`` ``-48.0 .. +144.0``,
  769 points with the tail, 673 without), with ``reference_index`` /
  ``horizon_end_index`` pinned in the top-level ``grid`` meta;
- full Layer 1 curves per grid point (``p_ms``, ``s_ms``, ``t_ms``, ``d``,
  ``delta_phi_h``, ``sol_min``, ``spontaneous_duration_h``) and the Layer 2
  outputs (``d_bar`` / ``reserve_score`` taken from the evaluator's own causal
  recovery curves, per-point ``state`` in ``awake_off_duty | duty | sleep``,
  per-point ``local_offset_minutes``, and the dual-gate eligible windows);
- per ``(scenario, arm, sample)``: Raw (native plan, violations preserved) vs
  Effective (Fallback to the Instinctive Sleeper) vs Realized Sensitivity
  views, strict-gate diagnostics, KPIs exactly matching
  ``evaluate_sleep_plan``, ``compare_sleep_plans`` deltas against the
  Instinctive Sleeper baseline, and the 144 h tail KPIs;
- heavy per-point arrays live once in a deduplicated top-level ``grids``
  array referenced by ``grid_id`` (content-identical grids share one entry),
  so ``panel-data.json`` stays compact;
- strict sanitization: prompts, raw model outputs, tool-call transcripts,
  usage/latency, API keys and any local filesystem/``.db`` path never enter
  the snapshot; a fail-closed final scan refuses to emit leaking JSON.

Read-only contract: the exporter never mutates Layer 1 physics (ADR-0003) or
Layer 2 gate rules (#24); it only reads frozen fixtures + traces and re-derives
the continuous Layer 1 curves through the exact public APIs the Layer 2
evaluator itself uses (``api.compute`` + ``ReplayContext`` + ``PhaseTrack``),
so the sampled curves and the KPIs agree with ``evaluate_sleep_plan`` by
construction.
"""
from copy import deepcopy
from dataclasses import fields as dataclass_fields
from datetime import timedelta
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from app.contracts.time import dt, interval, merge, stamp
from app.evaluation import compare_sleep_plans, evaluate_sleep_plan
from app.evaluation.constants import (CURVE_HISTORY_HOURS, GRID_STEP_HOURS,
                                      NATURAL_SEARCH_MIN_HOURS, SOL_HARD_GATE_MINUTES)
from app.evaluation.report import (BlockDiagnostics, CircadianAlignment, CircadianDayDeviation,
                                   GateFailure, RealizedBlock, RealizedSensitivity,
                                   RecoveryCurve, SleepPlanReport, ValidityGate, WakingQuality,
                                   WakingQualitySample)
from app.evaluation.replay_context import ReplayContext
from app.evaluation.trajectory import PhaseTrack, alertness_at
from app.evaluation.waking import local_daytime_spans, local_timezone_at
from app.sleep_model import api
from app.sleep_model.literature import (BIFURCATION_LONG_HOURS, MODE_BPRIME, local_clock_hours,
                                        sleep_latency_minutes, sleep_termination_threshold_ms,
                                        spontaneous_sleep_duration_hours)

from .extractor import canonical_bytes
from .fixtures import Scenario, load_scenarios
from .runner import read_trace_lines
from .version import HARNESS_VERSION

PANEL_SCHEMA_VERSION = 'rooster-panel-v1'

#: Grid geometry (ADR-0004): one 15 min lattice anchored at the Reference
#: Time. The step and the pre-t0 history span reuse the Layer 2 evaluator's
#: own shared constants (``GRID_STEP_HOURS`` / ``CURVE_HISTORY_HOURS``) so the
#: export grid and the evaluator's recovery curve can never drift apart;
#: only the panel's planning-window / tail spans are exporter-local geometry.
GRID_HORIZON_HOURS = 120.0
GRID_TAIL_HOURS = 24.0

#: Decimal places by value family (ADR-0004 volume convention):
#: milliseconds 2, hours 3, dimensionless / slow-debt 4, scores 2.
ROUND_MS = 2
ROUND_HOURS = 3
ROUND_DIM = 4
ROUND_SCORE = 2

#: Dual-gate admission shading thresholds reuse the ADR-0002 primary-source
#: gates verbatim (the SOL hard gate and the Vital-Lopez Eq 3 long-sleep
#: bifurcation boundary), so the shading and the gates cannot drift apart.

#: Fail-closed sanitization (ADR-0004). Denylisted keys are dropped wherever
#: they appear; string values matching a leak pattern are redacted before
#: serialization and the final serialized text is scanned again -- any
#: surviving hit aborts the export instead of writing the file.
REDACTED = '[redacted]'
DENYLIST_KEYS = frozenset({
    'prompt', 'prompts', 'messages', 'tool_calls', 'raw_response', 'raw_output',
    'completion', 'completions', 'parse_error', 'finish_reason', 'api_key',
    'api_keys', 'authorization', 'usage', 'usage_totals', 'latency_ms',
    'latency_totals_ms', 'rounds', 'environment', 'env',
})
LEAK_VALUE_PATTERNS = ('sk-', 'minimax_api_key', 'api_key=', 'bearer ',
                       'kernel.db', '.db', 'c:/', 'c:\\', 'd:/', 'd:\\',
                       'begin private key', 'raw_response', 'raw prompt')
LEAK_TEXT_PATTERNS = ('sk-', 'minimax_api_key', 'api_key', 'kernel.db', '.db',
                      'c:/', 'd:/', 'raw_response', 'prompt')

#: General absolute-path leak shapes (Spec NB4, PR #33 R1 review): any
#: Windows drive-letter path (``E:/``, ``f:\\``, ...) and common POSIX home
#: prefixes, checked in addition to the explicit substrings above.
LEAK_VALUE_REGEXES = (re.compile(r'[a-z]:[/\\]'), re.compile(r'/(users|home)/'))
LEAK_TEXT_REGEXES = (re.compile(r'[a-z]:[/\\]'), re.compile(r'/(users|home)/'))

#: Bilingual scenario insight (display strings only, structured summary).
_SCENARIO_INSIGHT = {
    'eva-a-lhr-outbound-20261112T1300Z': {
        'en': 'Pre-flight evening in Hong Kong with two fragmented pre-departure naps in '
              'history; the 0255 HKG-LHR night departure (14.35 h) and the 0250 LHR-HKG '
              'return both fall inside the 120 h window.',
        'zh': '香港出发前夜，历史含两段碎片化的出发前小睡；02:55 HKG→LHR 夜航（14.35 h）'
              '与 02:50 LHR→HKG 回程均落在 120 h 窗口内。',
    },
    'eva-b-lhr-return-prep-20261114T1200Z': {
        'en': 'London afternoon between the two LHR legs: fragmented post-flight sleep '
              'history, the 0250 LHR-HKG red-eye departs 5.8 h after the Reference Time.',
        'zh': '两段 LHR 航段之间的伦敦午后：落地后睡眠历史碎片化，02:50 LHR→HKG 红眼航班'
              '在 Reference Time 后 5.8 h 起飞。',
    },
    'eva-c-syd-outbound-20261118T0400Z': {
        'en': 'Full pre-trip planning moment at home: the 0139 HKG-SYD (9.05 h) departs '
              '20.75 h after the Reference Time and the 0138 SYD-HKG return lands inside '
              'the window.',
        'zh': '出发前在家的完整规划时刻：01:39 HKG→SYD（9.05 h）在 Reference Time 后 '
              '20.75 h 起飞，01:38 SYD→HKG 回程在窗口内落地。',
    },
    'eva-d-syd-arrival-20261119T1100Z': {
        'en': 'Arrival day in Sydney after the 0139 leg; a 24.3 h free recovery gap '
              'precedes the 0138 SYD-HKG return departure.',
        'zh': '01:39 航段抵达悉尼后的当天：在 01:38 SYD→HKG 回程起飞前有 24.3 h 的'
              '自由恢复间隔。',
    },
    'eva-e-syd-return-recovery-20261120T1200Z': {
        'en': 'Anchored 40 min into the 0138 SYD-HKG return flight; the whole '
              'post-landing recovery horizon is plannable free time.',
        'zh': '锚定在 01:38 SYD→HKG 回程航班起飞后 40 min；落地后的整个恢复视界都是'
              '可规划的自由时间。',
    },
    'eva-f-pek-short-turn-20261130T0500Z': {
        'en': 'Same-day HKG-PEK-HKG short turn: the 0386 leg has just landed and the 0391 '
              'PEK-HKG leg departs 45 min after the Reference Time; the post-turn evening '
              'is the planning target.',
        'zh': '当日 HKG-PEK-HKG 短 turnaround：0386 航段刚落地，0391 PEK→HKG 航段在 '
              'Reference Time 后 45 min 起飞；过站后的傍晚是规划目标。',
    },
}

_SCENARIO_LABELS = {
    'eva-a-lhr-outbound-20261112T1300Z': ('Eva A', 'HKG–LHR outbound'),
    'eva-b-lhr-return-prep-20261114T1200Z': ('Eva B', 'LHR return prep'),
    'eva-c-syd-outbound-20261118T0400Z': ('Eva C', 'SYD outbound'),
    'eva-d-syd-arrival-20261119T1100Z': ('Eva D', 'SYD arrival'),
    'eva-e-syd-return-recovery-20261120T1200Z': ('Eva E', 'SYD return recovery'),
    'eva-f-pek-short-turn-20261130T0500Z': ('Eva F', 'PEK short turn'),
}

_ARM_META = {
    'instinctive': {'label': 'Instinctive Sleeper', 'role': 'baseline'},
    'vanilla_llm': {'label': 'Vanilla LLM', 'role': 'comparison'},
    'rooster_full': {'label': 'Rooster Full', 'role': 'comparison'},
}


class PanelExportError(ValueError):
    """A trace/fixture input cannot be exported safely or consistently."""


# ---------------------------------------------------------------------------
# Sanitization
# ---------------------------------------------------------------------------

def _leaky_string(value):
    lowered = value.lower()
    if any(pattern in lowered for pattern in LEAK_VALUE_PATTERNS):
        return True
    return any(regex.search(lowered) for regex in LEAK_VALUE_REGEXES)


def _redact_value(value):
    if isinstance(value, str):
        if _leaky_string(value):
            return REDACTED
        return value
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_value(item) for key, item in value.items()}
    return value


def _sanitize(node):
    """Deep-copy ``node`` dropping denylisted keys and redacting leaky values."""
    if isinstance(node, dict):
        result = {}
        for key, item in node.items():
            if str(key).lower() in DENYLIST_KEYS:
                continue
            result[key] = _sanitize(item)
        return result
    if isinstance(node, list):
        return [_sanitize(item) for item in node]
    return _redact_value(node)


def _assert_no_leakage(text):
    lowered = text.lower()
    for pattern in LEAK_TEXT_PATTERNS:
        if pattern in lowered:
            raise PanelExportError(
                f'exported snapshot failed the leak scan (pattern {pattern!r}); '
                'refusing to emit unsanitized JSON')
    for regex in LEAK_TEXT_REGEXES:
        if regex.search(lowered):
            raise PanelExportError(
                f'exported snapshot failed the leak scan (pattern {regex.pattern!r}); '
                'refusing to emit unsanitized JSON')


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _round(value, digits):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, digits)


def _hours_between(a, b):
    return (b - a).total_seconds() / 3600.0


def _offset_hours(t0, instant):
    return round(_hours_between(t0, instant), ROUND_HOURS)


def _known_kwargs(cls, data):
    """Keep only the dataclass's own fields (robust to additive trace fields)."""
    names = {field.name for field in dataclass_fields(cls)}
    return {key: value for key, value in data.items() if key in names}


def _report_from_dict(data) -> SleepPlanReport:
    """Rebuild the frozen report dataclasses from a stored trace report dict.

    The trace embeds ``SleepPlanReport.to_dict()`` verbatim, so reconstruction
    is lossless and the real ``compare_sleep_plans`` seam operates on the real
    dataclasses (exact agreement with Layer 2 by construction). Unknown or
    injected keys are ignored.
    """
    curve = data['recovery_curve']
    alignment = data['circadian_alignment']
    quality = data['waking_quality']
    gate = data['validity_gate']

    def _waking(quality_data):
        return WakingQuality(
            **_known_kwargs(WakingQuality,
                            {key: value for key, value in quality_data.items()
                             if key != 'awake_rt_samples'}),
            awake_rt_samples=[WakingQualitySample(**_known_kwargs(WakingQualitySample, sample))
                              for sample in quality_data.get('awake_rt_samples', [])])

    def _alignment(alignment_data):
        return CircadianAlignment(
            days=[CircadianDayDeviation(**_known_kwargs(CircadianDayDeviation, day))
                  for day in alignment_data['days']],
            mean_cpd_hours=alignment_data['mean_cpd_hours'],
            max_cpd_hours=alignment_data['max_cpd_hours'])

    realized_view = None
    realized = data.get('realized_sensitivity')
    if realized:
        realized_view = RealizedSensitivity(
            per_block_diagnostics=[RealizedBlock(**_known_kwargs(RealizedBlock, block))
                                   for block in realized['per_block_diagnostics']],
            recovery_curve=RecoveryCurve(**_known_kwargs(RecoveryCurve,
                                                         realized['recovery_curve'])),
            circadian_alignment=_alignment(realized['circadian_alignment']),
            waking_quality=_waking(realized['waking_quality']))
    return SleepPlanReport(
        reference_time_utc=data['reference_time_utc'],
        horizon_hours=data['horizon_hours'],
        horizon_end_utc=data['horizon_end_utc'],
        timeline_identity=data['timeline_identity'],
        validity_gate=ValidityGate(
            passed=gate['passed'], criteria=dict(gate.get('criteria', {})),
            failure_reasons=[GateFailure(**_known_kwargs(GateFailure, reason))
                             for reason in gate.get('failure_reasons', [])]),
        per_block_diagnostics=[BlockDiagnostics(**_known_kwargs(BlockDiagnostics, block))
                               for block in data['per_block_diagnostics']],
        recovery_curve=RecoveryCurve(**_known_kwargs(RecoveryCurve, curve)),
        circadian_alignment=_alignment(alignment),
        waking_quality=_waking(quality),
        kernel=data['kernel'], api_version=data['api_version'],
        physiology_kernel=data['physiology_kernel'], realized_sensitivity=realized_view)


def _kpis_from_report(report) -> dict:
    """The panel KPI set, exactly the Layer 2 ``evaluate_sleep_plan`` outputs."""
    quality = report.waking_quality
    curve = report.recovery_curve
    blocks = report.per_block_diagnostics
    return {
        'w_eff': _round(quality.w_eff, ROUND_HOURS),
        'd_bar_end': _round(curve.d_bar_end, ROUND_DIM),
        'd_instant_end': _round(curve.d_instant_end, ROUND_DIM),
        'reserve_score_end': _round(curve.reserve_score[-1], ROUND_SCORE),
        'exceedance_340ms_h': _round(quality.supra_exceedance_hours, ROUND_HOURS),
        'supra_auc_ms_hours': _round(quality.supra_auc_ms_hours, ROUND_MS),
        'pvt_mean_ms': _round(quality.pvt_mean_rt_ms, ROUND_MS),
        'pvt_p95_ms': _round(quality.pvt_p95_rt_ms, ROUND_MS),
        'pvt_max_ms': _round(quality.pvt_max_rt_ms, ROUND_MS),
        'mean_reciprocal_rt_per_s': _round(quality.mean_reciprocal_rt_per_s, ROUND_DIM),
        'off_duty_awake_h': _round(quality.non_duty_awake_hours, ROUND_HOURS),
        'flexible_commitment_overlap_h': _round(quality.flexible_commitment_overlap_hours,
                                                ROUND_HOURS),
        'habit_deviation_h': _round(quality.habit_deviation_hours, ROUND_HOURS),
        'local_daytime_coverage_h': _round(quality.local_daytime_coverage_hours, ROUND_HOURS),
        'local_daytime_coverage_fraction': _round(quality.local_daytime_coverage_fraction,
                                                  ROUND_DIM),
        'cpd_mean_h': _round(report.circadian_alignment.mean_cpd_hours, ROUND_DIM),
        'cpd_max_h': _round(report.circadian_alignment.max_cpd_hours, ROUND_DIM),
        'total_sleep_h': _round(sum(block.planned_hours for block in blocks), ROUND_HOURS),
        'block_count': len(blocks),
        'gate_passed': bool(report.validity_gate.passed),
    }


def _comparison_vs_baseline(baseline_report, candidate_report):
    """``compare_sleep_plans`` deltas (candidate - baseline) plus derived fields.

    Canonical fields come verbatim from the Layer 2 ``compare_sleep_plans``
    dataclass; ``delta_reserve_score_end`` / ``delta_cpd_mean_h`` /
    ``delta_total_sleep_h`` / ``delta_block_count`` are derived display deltas
    computed from the same two reports (documented in ADR-0004).
    """
    comparison = compare_sleep_plans(baseline_report, candidate_report)
    quality_deltas = comparison.waking_quality_deltas
    return {
        'delta_w_eff': _round(comparison.delta_w_eff, ROUND_HOURS),
        'delta_d_bar_end': _round(comparison.delta_d_bar_end, ROUND_DIM),
        'delta_d_instant_end': _round(comparison.delta_d_instant_end, ROUND_DIM),
        'delta_reserve_score_end': _round(
            candidate_report.recovery_curve.reserve_score[-1]
            - baseline_report.recovery_curve.reserve_score[-1], ROUND_SCORE),
        'delta_exceedance_340ms_h': _round(quality_deltas.get('supra_exceedance_hours'),
                                           ROUND_HOURS),
        'delta_supra_auc_ms_hours': _round(quality_deltas.get('supra_auc_ms_hours'), ROUND_MS),
        'delta_pvt_mean_ms': _round(quality_deltas.get('pvt_mean_rt_ms'), ROUND_MS),
        'delta_pvt_p95_ms': _round(quality_deltas.get('pvt_p95_rt_ms'), ROUND_MS),
        'delta_pvt_max_ms': _round(quality_deltas.get('pvt_max_rt_ms'), ROUND_MS),
        'delta_off_duty_awake_h': _round(quality_deltas.get('non_duty_awake_hours'),
                                         ROUND_HOURS),
        'delta_cpd_mean_h': _round(candidate_report.circadian_alignment.mean_cpd_hours
                                   - baseline_report.circadian_alignment.mean_cpd_hours,
                                   ROUND_DIM),
        'delta_total_sleep_h': _round(
            sum(block.planned_hours for block in candidate_report.per_block_diagnostics)
            - sum(block.planned_hours for block in baseline_report.per_block_diagnostics),
            ROUND_HOURS),
        'delta_block_count': (len(candidate_report.per_block_diagnostics)
                              - len(baseline_report.per_block_diagnostics)),
        'common_awake_delta_rt_ms': _round(comparison.common_awake_delta_rt_ms, ROUND_MS),
        'waking_quality_deltas': {
            key: _round(value, ROUND_HOURS if key.endswith('hours') else ROUND_DIM)
            for key, value in quality_deltas.items()},
    }


def _failure_reasons_payload(reasons):
    return [{'code': reason.code, 'block_id': reason.block_id, 'detail': reason.detail}
            for reason in reasons]


def _sleep_blocks_payload(report, t0):
    """Per-``Sleep Block`` diagnostics (Track 1 badges + per-block card grid)."""
    result = []
    for block in report.per_block_diagnostics:
        start, end = dt(block.start_utc), dt(block.end_utc)
        result.append({
            'block_id': block.block_id,
            'start_utc': block.start_utc,
            'end_utc': block.end_utc,
            'start_offset_hours': _offset_hours(t0, start),
            'end_offset_hours': _offset_hours(t0, end),
            'track': block.track,
            'planned_hours': _round(block.planned_hours, ROUND_HOURS),
            'sol_minutes': _round(block.sol_minutes, ROUND_MS),
            'sol_optimal': bool(block.sol_optimal),
            'spontaneous_duration_h': _round(block.spontaneous_duration_hours, ROUND_HOURS),
            'realized_sleep_h': _round(block.realized_sleep_hours, ROUND_HOURS),
            'sleep_efficiency': _round(block.sleep_efficiency, ROUND_DIM),
            'unfilled_plan_h': _round(block.unfilled_plan_hours, ROUND_HOURS),
            'truncation_deficit_h': _round(block.truncation_deficit_hours, ROUND_HOURS),
            'cliff_margin_h': _round(block.cliff_margin_hours, ROUND_HOURS),
            'inertia_buffer_ok': bool(block.inertia_buffer_ok),
            'passed': bool(block.passed),
            'failure_reasons': _failure_reasons_payload(block.failure_reasons),
        })
    return result


def _blocks_payload(blocks, t0):
    result = []
    for block in sorted(blocks or [], key=lambda item: interval(item)[0]):
        start, end = interval(block)
        result.append({'id': str(block.get('id')),
                       'start_utc': stamp(start), 'end_utc': stamp(end),
                       'start_offset_hours': _offset_hours(t0, start),
                       'end_offset_hours': _offset_hours(t0, end),
                       'planned_hours': _round(_hours_between(start, end), ROUND_HOURS)})
    return result


def _realized_blocks_payload(view):
    return [{
        'block_id': block.block_id,
        'planned_hours': _round(block.planned_hours, ROUND_HOURS),
        'sol_minutes': _round(block.sol_minutes, ROUND_MS),
        'spontaneous_duration_h': _round(block.spontaneous_duration_hours, ROUND_HOURS),
        'realized_sleep_h': _round(block.realized_sleep_hours, ROUND_HOURS),
        'unachieved_h': _round(block.unachieved_hours, ROUND_HOURS),
        'realized_start_utc': block.realized_start_utc,
        'realized_end_utc': block.realized_end_utc,
    } for block in view.per_block_diagnostics]


def _dual_gate_windows(sol_minutes, natural_h, t0):
    """Contiguous grid runs with SOL <= 30 min AND Eq 3 > 6.0 h (ADR-0002)."""
    windows = []
    start_index = None
    for index, (sol, natural) in enumerate(zip(sol_minutes, natural_h)):
        eligible = (sol is not None and sol <= SOL_HARD_GATE_MINUTES
                    and natural is not None and natural > BIFURCATION_LONG_HOURS)
        if eligible and start_index is None:
            start_index = index
        elif not eligible and start_index is not None:
            windows.append((start_index, index - 1))
            start_index = None
    if start_index is not None:
        windows.append((start_index, len(sol_minutes) - 1))
    result = []
    for first, last in windows:
        start = t0 + timedelta(hours=GRID_STEP_HOURS * first - CURVE_HISTORY_HOURS)
        end = t0 + timedelta(hours=GRID_STEP_HOURS * (last + 1) - CURVE_HISTORY_HOURS)
        result.append({
            'start_utc': stamp(start), 'end_utc': stamp(end),
            'start_offset_hours': round(GRID_STEP_HOURS * first - CURVE_HISTORY_HOURS,
                                        ROUND_HOURS),
            'end_offset_hours': round(GRID_STEP_HOURS * (last + 1) - CURVE_HISTORY_HOURS,
                                      ROUND_HOURS),
        })
    return result


# ---------------------------------------------------------------------------
# Unified 15-min grid sampling (Layer 1 curves via the evaluator's own APIs)
# ---------------------------------------------------------------------------

class _GridBuilder:
    """Deduplicated grid store + the Layer 1/2 sampling seam.

    ``t0`` is set per scenario before that scenario's units are built and is
    embedded explicitly in every cache key, so correctness never rests on the
    assumption that different scenarios' snapshots necessarily differ
    (Standards NB5, PR #33 R1 review).
    """

    def __init__(self):
        self.t0 = None
        self.grids = []
        self._index = {}
        self._eval_cache = {}
        self._trajectory_cache = {}

    def grid_id(self, key, builder):
        """Return the id of the grid built by ``builder`` for ``key`` (deduped)."""
        if key not in self._index:
            payload = builder()
            payload['grid_id'] = len(self.grids)
            self._index[key] = payload['grid_id']
            self.grids.append(payload)
        return self._index[key]

    def evaluate(self, snapshot_source, blocks, *, horizon_hours, realized):
        """Cached ``evaluate_sleep_plan`` (mirrors the runner's EvaluationCache)."""
        key = ('eval', stamp(self.t0), canonical_bytes(snapshot_source),
               canonical_bytes(list(blocks)), float(horizon_hours), bool(realized))
        if key not in self._eval_cache:
            self._eval_cache[key] = evaluate_sleep_plan(
                deepcopy(snapshot_source), deepcopy(list(blocks)),
                reference_time_utc=stamp(self.t0), horizon_hours=float(horizon_hours),
                realized_sensitivity=realized)
        return self._eval_cache[key]

    def _trajectory(self, snapshot_source, blocks, *, horizon_hours):
        """Replay + phase track, built exactly like ``evaluate_sleep_plan``."""
        key = ('traj', stamp(self.t0), canonical_bytes(snapshot_source),
               canonical_bytes(list(blocks)), float(horizon_hours))
        if key not in self._trajectory_cache:
            end = self.t0 + timedelta(hours=float(horizon_hours))
            core = api.compute(deepcopy(snapshot_source), deepcopy(list(blocks)),
                               start_utc=stamp(self.t0), end_utc=stamp(end),
                               mode='forecast')
            snapshot = core['normalized']['snapshot']
            observed = core['actual_sleep']
            context = ReplayContext(snapshot, observed, self.t0, end)
            trajectory = context.trajectory(list(blocks))
            phase = PhaseTrack(core['trace'])
            starts = [segment[0] for segment in trajectory.segments]
            asleep = [bool(segment[2]) for segment in trajectory.segments]
            self._trajectory_cache[key] = (trajectory, phase, starts, asleep)
        return self._trajectory_cache[key]

    def build_grid(self, *, scenario, blocks, tail_blocks, curve_main, curve_tail,
                   duty_spans_all, include_tail=True):
        """Sample one full view grid on the unified 15-min lattice.

        ``curve_main`` is the evaluator's causal recovery curve over
        ``[t0-48h, t0+120h]``; ``curve_tail`` the 144 h combined curve whose
        points ``[horizon_end_index + 1, end)`` extend the lattice to
        ``+144 h`` with zero jump (the junction value stays the main curve's
        and is cross-checked against the tail curve). ``include_tail`` with a
        missing ``curve_tail`` is fail-closed: a clear
        :class:`PanelExportError` instead of a downstream ``AttributeError``.
        """
        t0 = self.t0
        home = scenario.profile.get('home_timezone', 'UTC')
        events = list(scenario.history) + list(scenario.duties) + list(scenario.tail_duties)
        if include_tail and curve_tail is None:
            raise PanelExportError(
                'include_tail=True requires the 144 h combined recovery curve '
                '(curve_tail); refusing to emit a tail-less document silently')
        trajectory, phase, starts, asleep_flags = self._trajectory(
            scenario.planner_snapshot(), blocks, horizon_hours=GRID_HORIZON_HOURS)
        with_tail = include_tail and curve_tail is not None
        if with_tail:
            tail_trajectory, tail_phase, tail_starts, tail_asleep = self._trajectory(
                scenario.full_snapshot(), list(blocks) + list(tail_blocks),
                horizon_hours=GRID_HORIZON_HOURS + GRID_TAIL_HOURS)

        reference_index = int(round(CURVE_HISTORY_HOURS / GRID_STEP_HOURS))
        horizon_end_index = reference_index + int(round(GRID_HORIZON_HOURS / GRID_STEP_HOURS))
        tail_count = int(round(GRID_TAIL_HOURS / GRID_STEP_HOURS)) if with_tail else 0
        total = horizon_end_index + 1 + tail_count

        state, p_ms, s_ms, t_ms, d_values = [], [], [], [], []
        delta_phi, sol_min, natural_h, offset_minutes = [], [], [], []
        d_bar, reserve = [], []

        for index in range(total):
            offset = GRID_STEP_HOURS * index - CURVE_HISTORY_HOURS
            instant = t0 + timedelta(hours=offset)
            in_tail = index > horizon_end_index
            if in_tail:
                point_trajectory, point_phase = tail_trajectory, tail_phase
                point_starts, point_asleep = tail_starts, tail_asleep
            else:
                point_trajectory, point_phase = trajectory, phase
                point_starts, point_asleep = starts, asleep_flags
            zone_name = local_timezone_at(events, instant, home)
            offset_minutes.append(int(round(
                ZoneInfo(zone_name).utcoffset(instant).total_seconds() / 60.0)))
            clock = local_clock_hours(instant, home_timezone=home)
            phase_offset = point_phase.at(instant)
            state_value = point_trajectory.state_at(instant)
            rt = alertness_at(point_trajectory, point_phase, instant, home)
            threshold = sleep_termination_threshold_ms(clock, phase_offset_hours=phase_offset)
            sol = sleep_latency_minutes(state_value, clock_hours=clock,
                                        phase_offset_hours=phase_offset)
            natural = spontaneous_sleep_duration_hours(
                state_value, onset_clock_hours=clock, phase_offset_hours=phase_offset,
                mode=MODE_BPRIME, max_hours=NATURAL_SEARCH_MIN_HOURS)
            asleep = point_asleep[_segment_index(point_starts, instant)]
            # ADR-0001 state precedence: Duty is an immovable hard-constraint
            # reality and wins over the replay's asleep flag, so a violating
            # Raw plan overlapping a flight can never relabel a duty span as
            # 'sleep' (no effect on compliant plans, which never overlap).
            if any(start <= instant < end for start, end in duty_spans_all):
                label = 'duty'
            elif asleep:
                label = 'sleep'
            else:
                label = 'awake_off_duty'
            if index <= horizon_end_index:
                curve = curve_main
            else:
                curve = curve_tail
            state.append(label)
            p_ms.append(_round(rt, ROUND_MS))
            s_ms.append(_round(state_value[0], ROUND_MS))
            t_ms.append(_round(threshold, ROUND_MS))
            d_values.append(_round(state_value[1], ROUND_DIM))
            delta_phi.append(_round(phase_offset, ROUND_DIM))
            sol_min.append(_round(sol, ROUND_MS))
            natural_h.append(_round(natural, ROUND_HOURS))
            d_bar.append(_round(curve.d_bar[index], ROUND_DIM))
            reserve.append(_round(curve.reserve_score[index], ROUND_SCORE))

        # Zero-jump guard at the tail junction (+120 h): the 144 h combined
        # replay shares the causal mask up to the horizon end, so its junction
        # value must reproduce the main curve's exactly.
        if include_tail:
            junction_main = curve_main.d_bar[horizon_end_index]
            junction_tail = curve_tail.d_bar[horizon_end_index]
            if abs(junction_main - junction_tail) > 1e-9:
                raise PanelExportError(
                    'recovery curve jump at the tail junction '
                    f'({junction_main} vs {junction_tail})')

        return {
            'point_count': total,
            'covers_tail': bool(include_tail),
            'state': state,
            'p_ms': p_ms,
            's_ms': s_ms,
            't_ms': t_ms,
            'd': d_values,
            'delta_phi_h': delta_phi,
            'sol_min': sol_min,
            'spontaneous_duration_h': natural_h,
            'd_bar': d_bar,
            'reserve_score': reserve,
            'local_offset_minutes': offset_minutes,
            'dual_gate_windows': _dual_gate_windows(sol_min, natural_h, t0),
        }


def _segment_index(starts, instant):
    """Index of the replay segment whose span contains ``instant``."""
    low, high = 0, len(starts)
    while low < high:
        mid = (low + high) // 2
        if starts[mid] <= instant:
            low = mid + 1
        else:
            high = mid
    return max(0, low - 1)


# ---------------------------------------------------------------------------
# Scenario context
# ---------------------------------------------------------------------------

def _scenario_context(scenario: Scenario, include_tail: bool) -> dict:
    t0 = dt(scenario.reference_time_utc)
    tail_start = t0 + timedelta(hours=scenario.horizon_hours)
    grid_end = tail_start + timedelta(hours=GRID_TAIL_HOURS) if include_tail else tail_start
    grid_start = t0 - timedelta(hours=CURVE_HISTORY_HOURS)
    events = list(scenario.history) + list(scenario.duties) + list(scenario.tail_duties)
    home = scenario.profile.get('home_timezone', 'UTC')

    duties = []
    for event, window in ([(event, 'planning') for event in scenario.duties]
                          + [(event, 'tail') for event in scenario.tail_duties]):
        start, end = interval(event)
        origin = event.get('origin')
        destination = event.get('destination')
        label = f'{origin} → {destination}' if origin and destination else \
            str(event.get('title') or event.get('kind') or 'Duty')
        duties.append({
            'id': str(event.get('id')),
            'kind': str(event.get('kind')),
            'flight_id': event.get('flight_id'),
            'label': label,
            'origin': origin, 'destination': destination,
            'origin_timezone': event.get('origin_timezone'),
            'destination_timezone': event.get('destination_timezone'),
            'start_utc': stamp(start), 'end_utc': stamp(end),
            'start_offset_hours': _offset_hours(t0, start),
            'end_offset_hours': _offset_hours(t0, end),
            'window': window,
        })

    commitments = []
    for event in events:
        if event.get('kind') != 'commitment':
            continue
        start, end = interval(event)
        commitments.append({
            'id': str(event.get('id')),
            'label': str(event.get('title') or 'Commitment'),
            'locked': bool(event.get('locked', True)),
            'start_utc': stamp(start), 'end_utc': stamp(end),
            'start_offset_hours': _offset_hours(t0, start),
            'end_offset_hours': _offset_hours(t0, end),
        })

    history = []
    for event in scenario.history:
        start, end = interval(event)
        clipped_start, clipped_end = max(start, grid_start), min(end, t0)
        if clipped_end <= clipped_start:
            continue
        history.append({'id': str(event.get('id')), 'role': event.get('role'),
                        'source': event.get('source'),
                        'start_utc': stamp(clipped_start), 'end_utc': stamp(clipped_end),
                        'start_offset_hours': _offset_hours(t0, clipped_start),
                        'end_offset_hours': _offset_hours(t0, clipped_end)})

    daytime = [{'start_utc': stamp(a), 'end_utc': stamp(b),
                'start_offset_hours': _offset_hours(t0, a),
                'end_offset_hours': _offset_hours(t0, b)}
               for a, b in local_daytime_spans(grid_start, grid_end, home, events)]

    profile = scenario.profile
    name, subtitle = _SCENARIO_LABELS.get(
        scenario.scenario_id, ('Eva', scenario.fixture.get('route_family') or ''))
    insight = _SCENARIO_INSIGHT.get(scenario.scenario_id, {
        'en': scenario.fixture.get('description') or '', 'zh': ''})
    return {
        'scenario_id': scenario.scenario_id,
        'name': name,
        'label': f'{name} · {subtitle}',
        'frozen_moment': scenario.fixture.get('frozen_moment'),
        'route_family': scenario.fixture.get('route_family'),
        'insight': {'en': insight.get('en', ''), 'zh': insight.get('zh', '')},
        'reference_time_utc': scenario.reference_time_utc,
        'horizon_hours': scenario.horizon_hours,
        'home_timezone': home,
        'habits': {
            'bed_local_hour': profile.get('preferred_sleep_start_hour'),
            'wake_local_hour': profile.get('habit_wake_local'),
            'sleep_need_hours': profile.get('sleep_need_hours'),
        },
        'duties': duties,
        'commitments': commitments,
        'actual_sleep_history': history,
        'local_daytime_windows': daytime,
        'tail_window': {
            'start_utc': stamp(tail_start),
            'end_utc': stamp(grid_end),
            'hours': GRID_TAIL_HOURS if include_tail else 0.0,
            'duty_count': len(scenario.tail_duties),
        },
    }


# ---------------------------------------------------------------------------
# Per-unit view building
# ---------------------------------------------------------------------------

def _view_payload(*, builder: _GridBuilder, scenario: Scenario, blocks, report,
                  report_144, tail_blocks, kind, baseline_report, include_tail,
                  duty_spans_all):
    t0 = dt(scenario.reference_time_utc)
    grid_key = ('main', scenario.scenario_id, canonical_bytes(list(blocks)), include_tail)
    grid_id = builder.grid_id(grid_key, lambda: builder.build_grid(
        scenario=scenario, blocks=blocks, tail_blocks=tail_blocks,
        curve_main=report.recovery_curve,
        curve_tail=report_144.recovery_curve if report_144 else None,
        duty_spans_all=duty_spans_all, include_tail=include_tail))
    view = {
        'kind': kind,
        'blocks': _blocks_payload(blocks, t0),
        'validity_gate': {
            'passed': bool(report.validity_gate.passed),
            'criteria': dict(report.validity_gate.criteria),
            'failure_reasons': _failure_reasons_payload(report.validity_gate.failure_reasons),
        },
        'sleep_blocks': _sleep_blocks_payload(report, t0),
        'kpis': _kpis_from_report(report),
        'cpd_daily': [{'day': day.day_index, 'start_utc': day.start_utc,
                       'end_utc': day.end_utc,
                       'x': _round(day.x_hours, ROUND_DIM),
                       'y': _round(day.y_hours, ROUND_DIM),
                       'cpd': _round(day.cpd_hours, ROUND_DIM)}
                      for day in report.circadian_alignment.days],
        'grid_id': grid_id,
    }
    realized_view = report.realized_sensitivity
    if realized_view is not None:
        realized_blocks = [{'id': f'realized-{block.block_id}',
                            'start_utc': block.realized_start_utc,
                            'end_utc': block.realized_end_utc}
                           for block in realized_view.per_block_diagnostics
                           if block.realized_start_utc and block.realized_end_utc]
        realized_grid_key = ('realized', scenario.scenario_id,
                             canonical_bytes(realized_blocks))
        realized_grid_id = builder.grid_id(realized_grid_key, lambda: builder.build_grid(
            scenario=scenario, blocks=realized_blocks, tail_blocks=[],
            curve_main=realized_view.recovery_curve, curve_tail=None,
            duty_spans_all=duty_spans_all, include_tail=False))
        quality = realized_view.waking_quality
        curve = realized_view.recovery_curve
        view['realized'] = {
            'blocks': _realized_blocks_payload(realized_view),
            'kpis': {
                'w_eff': _round(quality.w_eff, ROUND_HOURS),
                'd_bar_end': _round(curve.d_bar_end, ROUND_DIM),
                'reserve_score_end': _round(curve.reserve_score[-1], ROUND_SCORE),
                'exceedance_340ms_h': _round(quality.supra_exceedance_hours, ROUND_HOURS),
                'pvt_mean_ms': _round(quality.pvt_mean_rt_ms, ROUND_MS),
                'pvt_p95_ms': _round(quality.pvt_p95_rt_ms, ROUND_MS),
                'off_duty_awake_h': _round(quality.non_duty_awake_hours, ROUND_HOURS),
                'cpd_mean_h': _round(realized_view.circadian_alignment.mean_cpd_hours,
                                     ROUND_DIM),
            },
            'grid_id': realized_grid_id,
        }
    else:
        view['realized'] = None
    view['kpi_144h'] = _kpis_from_report(report_144) if report_144 is not None else None
    if baseline_report is not None:
        view['comparison'] = _comparison_vs_baseline(baseline_report, report)
    else:
        view['comparison'] = None
    return view


def _build_run(*, builder: _GridBuilder, scenario: Scenario, line, sample_index,
               baseline_line, duty_spans_all, include_tail):
    final = line['final']
    native_blocks = list(final.get('native_blocks') or [])
    evaluated_blocks = list(final.get('evaluated_blocks') or [])
    native_valid = bool(final.get('native_valid'))
    used_fallback = bool(final.get('used_fallback'))
    tail_blocks = list((line.get('tail') or {}).get('blocks') or [])

    baseline_report = None
    if baseline_line is not None and line['arm'] != 'instinctive':
        baseline_report = _report_from_dict(baseline_line['evaluation_120h'])

    # Effective view: the stored Layer 2 evaluation of the evaluated
    # (fallback-aware) plan -- byte-for-byte what the runner recorded.
    effective_report = _report_from_dict(line['evaluation_120h'])
    report_144 = None
    if include_tail:
        stored_144 = line.get('evaluation_144h')
        report_144 = (_report_from_dict(stored_144) if stored_144
                      else builder.evaluate(scenario.full_snapshot(),
                                            evaluated_blocks + tail_blocks,
                                            horizon_hours=GRID_HORIZON_HOURS + GRID_TAIL_HOURS,
                                            realized=False))
    effective_view = _view_payload(
        builder=builder, scenario=scenario, blocks=evaluated_blocks,
        report=effective_report, report_144=report_144, tail_blocks=tail_blocks,
        kind='effective', baseline_report=baseline_report, include_tail=include_tail,
        duty_spans_all=duty_spans_all)

    # Raw view: the arm's native plan with its violations preserved. A
    # gate-passing native plan IS the effective plan (shared grid); a failed
    # plan gets a fresh planned-view evaluation, or null when the plan is
    # structurally unevaluable (overlapping/out-of-horizon blocks).
    if native_valid:
        raw_view = dict(effective_view)
        raw_view['kind'] = 'raw'
    else:
        raw_report = None
        if native_blocks:
            try:
                raw_report = builder.evaluate(scenario.planner_snapshot(), native_blocks,
                                              horizon_hours=scenario.horizon_hours,
                                              realized=False)
            except ValueError:
                raw_report = None
        if raw_report is not None:
            raw_144 = None
            if include_tail:
                try:
                    raw_144 = builder.evaluate(
                        scenario.full_snapshot(), native_blocks + tail_blocks,
                        horizon_hours=GRID_HORIZON_HOURS + GRID_TAIL_HOURS, realized=False)
                except ValueError:
                    raw_144 = None
            raw_view = _view_payload(
                builder=builder, scenario=scenario, blocks=native_blocks,
                report=raw_report, report_144=raw_144, tail_blocks=tail_blocks,
                kind='raw', baseline_report=baseline_report, include_tail=include_tail,
                duty_spans_all=duty_spans_all)
        else:
            raw_view = None

    return {
        'sample_index': sample_index,
        'native_valid': native_valid,
        'failure_kind': final.get('failure_kind'),
        'failure_reasons': list(final.get('failure_reasons') or []),
        'used_fallback': used_fallback,
        'effective_source': 'raw' if not used_fallback else 'baseline_fallback',
        'is_baseline': line['arm'] == 'instinctive',
        'raw': raw_view,
        'effective': effective_view,
    }


# ---------------------------------------------------------------------------
# Export entry points
# ---------------------------------------------------------------------------

def export_panel_data(trace_path=None, *, trace_lines=None, fixture_dir=None,
                      scenario_ids=None, arms=None, samples=None,
                      include_tail=True) -> dict:
    """Build the ``rooster-panel-v1`` payload (read-only; returns a plain dict).

    ``trace_path`` (a ``traces.jsonl``) or an in-memory ``trace_lines`` list
    supplies the per-unit arm results; heavy per-point arrays are deduplicated
    into the top-level ``grids`` array. Arm names are consumed verbatim from
    the traces (registry agnostic), so ``rooster_full`` plugs in with zero
    exporter changes.
    """
    if trace_lines is None:
        if trace_path is None:
            raise PanelExportError('export_panel_data needs trace_path or trace_lines')
        trace_lines = read_trace_lines(trace_path)
    if not trace_lines:
        raise PanelExportError('no trace records found; nothing to export')

    units = {}
    snapshot_time = None
    trace_schema_version = None
    for line in trace_lines:
        missing = [key for key in ('scenario_id', 'arm', 'sample_index', 'final',
                                   'evaluation_120h') if key not in line]
        if missing:
            raise PanelExportError(
                f'trace line missing required fields {missing}; refusing to export '
                'an incomplete unit')
        unit = (line['scenario_id'], line['arm'], int(line['sample_index']))
        units[unit] = line                       # last record per unit wins (runner contract)
        wall = line.get('wall_clock_utc')
        if wall and (snapshot_time is None or wall > snapshot_time):
            snapshot_time = wall
        trace_schema_version = trace_schema_version or line.get('schema_version')
    if arms:
        wanted = set(arms)
        units = {unit: line for unit, line in units.items() if unit[1] in wanted}
    if samples is not None:
        wanted_samples = set(samples)
        units = {unit: line for unit, line in units.items()
                 if unit[2] in wanted_samples}
    if scenario_ids:
        wanted_scenarios = set(scenario_ids)
        units = {unit: line for unit, line in units.items()
                 if unit[0] in wanted_scenarios}
    if not units:
        raise PanelExportError('no trace units left after filtering; nothing to export')

    scenarios = {scenario.scenario_id: scenario
                 for scenario in load_scenarios(fixture_dir, None)}
    for scenario_id in sorted({unit[0] for unit in units}):
        if scenario_id not in scenarios:
            raise PanelExportError(f'no frozen fixture found for trace scenario {scenario_id}')
    for unit, line in units.items():
        fingerprints = (line.get('run') or {}).get('fingerprints') or {}
        recorded = fingerprints.get('fixture_sha256')
        if isinstance(recorded, dict):
            recorded = recorded.get(unit[0])
        if recorded is not None and recorded != scenarios[unit[0]].fixture['fixture_sha256']:
            raise PanelExportError(f'fixture SHA256 mismatch for trace scenario {unit[0]}')

    trace_scenario_ids = sorted({unit[0] for unit in units})
    arm_order = []
    for unit in sorted(units):
        if unit[1] not in arm_order:
            arm_order.append(unit[1])
    if 'instinctive' in arm_order:               # baseline first, then the rest
        arm_order = ['instinctive'] + sorted(arm for arm in arm_order
                                             if arm != 'instinctive')
    else:
        arm_order = sorted(arm_order)

    builder = _GridBuilder()
    payload_scenarios = []
    for scenario_id in trace_scenario_ids:
        scenario = scenarios[scenario_id]
        builder.t0 = dt(scenario.reference_time_utc)
        context = _scenario_context(scenario, include_tail)
        duty_spans_all = merge(
            [interval(event) for event in scenario.duties + scenario.tail_duties])
        baseline_lines = {unit[2]: line for unit, line in units.items()
                          if unit[0] == scenario_id and unit[1] == 'instinctive'}
        runs = {}
        for arm in arm_order:
            arm_units = sorted(unit for unit in units
                               if unit[0] == scenario_id and unit[1] == arm)
            if not arm_units:
                continue
            runs[arm] = [_build_run(builder=builder, scenario=scenario,
                                    line=units[unit], sample_index=unit[2],
                                    baseline_line=baseline_lines.get(unit[2]),
                                    duty_spans_all=duty_spans_all,
                                    include_tail=include_tail)
                         for unit in arm_units]
        context['runs'] = runs
        payload_scenarios.append(context)

    def source_field(key):
        values = {(line.get('run') or {}).get(key) for line in units.values()}
        values.discard(None)
        return next(iter(values)) if len(values) == 1 else ('mixed' if values else None)

    source = {
        'kind': 'ablation-traces',
        'trace_schema_version': trace_schema_version,
        'harness_version': HARNESS_VERSION,
        'mode': source_field('mode'),
        'provider': source_field('provider'),
        'model': source_field('model'),
        'arms': arm_order,
        'samples_per_arm': max(len({unit[2] for unit in units if unit[1] == arm})
                               for arm in arm_order) if arm_order else 0,
        'unit_count': len(units),
        'snapshot_time_utc': snapshot_time,
    }
    arm_payload = {arm: dict(_ARM_META.get(arm)
                             or {'label': arm.replace('_', ' ').title(),
                                 'role': 'comparison'})
                   for arm in arm_order}

    tail_end_offset = GRID_HORIZON_HOURS + GRID_TAIL_HOURS if include_tail \
        else GRID_HORIZON_HOURS
    point_count_full = int(round((CURVE_HISTORY_HOURS + tail_end_offset)
                                 / GRID_STEP_HOURS)) + 1
    payload = {
        'schema_version': PANEL_SCHEMA_VERSION,
        'source': source,
        'grid': {
            'step_minutes': int(round(GRID_STEP_HOURS * 60.0)),
            'start_offset_hours': -CURVE_HISTORY_HOURS,
            'horizon_end_offset_hours': GRID_HORIZON_HOURS,
            'tail_end_offset_hours': tail_end_offset,
            'offset_hours': [round(GRID_STEP_HOURS * index - CURVE_HISTORY_HOURS, ROUND_HOURS)
                             for index in range(point_count_full)],
            'reference_index': int(round(CURVE_HISTORY_HOURS / GRID_STEP_HOURS)),
            'horizon_end_index': int(round((CURVE_HISTORY_HOURS + GRID_HORIZON_HOURS)
                                           / GRID_STEP_HOURS)),
            'point_count_full': point_count_full,
            'point_count_core': int(round((CURVE_HISTORY_HOURS + GRID_HORIZON_HOURS)
                                          / GRID_STEP_HOURS)) + 1,
        },
        'arms': arm_payload,
        'grids': builder.grids,
        'scenarios': payload_scenarios,
    }
    return _sanitize(payload)


def write_panel_data(payload, output_path, *, indent=False) -> Path:
    """Serialize deterministically (sorted keys, compact) and fail closed on
    any leak pattern before the file is written."""
    text = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, indent=2 if indent else None)
    _assert_no_leakage(text)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + '\n', encoding='utf-8', newline='\n')
    return path
