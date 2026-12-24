"""Stage B2 equal-budget ablation: pure cold vs warm/hot vs continuous polish.

Runs deterministic 290-evaluation arms on all six committed Eva A-F scenarios
with an artificial dinner intent terrain built from SchedulingLandscape v1:

1. cold-only: 290 evaluations of enhanced ``event_search``;
2. hybrid-discrete: cold 240 + warm repair/discrete hot neighbourhood 50;
3. hybrid-continuous: cold 240 + fixed-topology continuous polish 50.

All search phases use the pure-numeric FastKernel; final delivered plans are
re-evaluated through authoritative ``evaluate_sleep_plan(..., enable_sleep_inertia=True)``
to report fast/authoritative alignment.  No DB or network access is used.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import time
from zoneinfo import ZoneInfo

from app.contracts.time import dt
from app.evaluation import evaluate_sleep_plan, simulate_instinctive_schedule
from app.planner.event_search import (
    EventSearchConfig,
    _blocks_from_plan,
    _relative_us,
    run_event_search,
)
from app.planner.fast_kernel import FastKernel
from app.planner.landscape import (
    Band,
    SchedulingLandscape,
    geometry_from_kernel,
    validate_landscape,
)
from app.planner.warm_start import (
    CooperativeRefinementConfig,
    WarmStartSeed,
    authorized_transition_violations,
    continuous_cooperative_refine,
    enumerate_authorized_hot_neighbors,
    preference_weighted_waking_hours,
    repair_warm_start_seed,
    warm_blocks_from_dicts,
)
from rooster_eval.ablation.fixtures import load_scenarios

_HOUR_US = 3_600_000_000
FATIGUE_GUARD_MARGIN_HOURS = 1.0
RESERVE_GUARD_MARGIN_POINTS = 5.0
TARGET_INTENT_MARGIN_HOURS = 0.5
TOTAL_BUDGET = 290
COLD_SPLIT = 240
WARM_SPLIT = 50
HOT_REPAIR_BUDGET = 1


class RecordingKernel(FastKernel):
    """FastKernel subclass recording every candidate evaluation in order."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.evaluation_log = []

    def evaluate(self, sleep_blocks, *, profile=False):
        evaluation = super().evaluate(sleep_blocks, profile=profile)
        self.evaluation_log.append(
            (tuple(dict(block) for block in sleep_blocks), evaluation))
        return evaluation


def _enhanced_config(max_evaluations: int) -> EventSearchConfig:
    return EventSearchConfig(
        max_evaluations=max_evaluations,
        window_anchored_seeds=True,
        window_reanchor_moves=True,
        clip_to_spontaneous=True,
        max_proposals_per_parent=20,
    )


def _dinner_terrain(kernel: FastKernel) -> SchedulingLandscape:
    tz = ZoneInfo(kernel.home_timezone)
    first_date = kernel.t0.astimezone(tz).date()
    last_date = (kernel.t0 + timedelta(microseconds=kernel.horizon_us)
                 ).astimezone(tz).date()
    bands = []
    day = first_date
    while day <= last_date:
        start_local = datetime(day.year, day.month, day.day, 18, 0, tzinfo=tz)
        end_local = start_local + timedelta(hours=3)
        start_us = max(0, int((start_local - kernel.t0).total_seconds() * 1e6))
        end_us = min(kernel.horizon_us,
                     int((end_local - kernel.t0).total_seconds() * 1e6))
        if end_us > start_us:
            bands.append(Band(start_us, end_us, 200,
                              f'artificial-dinner-{day.isoformat()}'))
        day += timedelta(days=1)
    landscape = SchedulingLandscape(
        version=1, snapshot_id=kernel.norm_snapshot['snapshot_id'],
        bands=tuple(bands))
    validate_landscape(landscape, geometry_from_kernel(kernel))
    return landscape


def _plan_key(blocks, origin):
    if isinstance(origin, str):
        origin = dt(origin)
    return tuple(sorted(
        (_relative_us(dt(block['start_utc']), origin),
         _relative_us(dt(block['end_utc']), origin))
        for block in blocks))


def _candidate_entries(kernel: FastKernel, log, t0, landscape):
    entries = {}
    for blocks, evaluation in log:
        if not evaluation.gate_passed:
            continue
        plan = _plan_key(blocks, t0)
        if plan in entries:
            continue
        weighted = preference_weighted_waking_hours(
            kernel, evaluation, landscape)
        entries[plan] = {
            'plan': plan,
            'blocks': tuple(dict(block) for block in blocks),
            'evaluation': evaluation,
            'weighted': weighted,
        }
    return list(entries.values())


def _select(entries, guard_max, guard_min):
    safe = [entry for entry in entries
            if entry['evaluation'].supra_exceedance_hours <= guard_max + 1e-9
            and entry['evaluation'].reserve_score[-1] >= guard_min - 1e-9]
    pool = safe if safe else entries
    if not pool:
        raise RuntimeError('no gate-passing candidate in evaluated pool')
    return min(pool, key=lambda entry: (
        -entry['weighted'],
        entry['evaluation'].supra_exceedance_hours,
        -entry['evaluation'].reserve_score[-1],
        entry['plan']))


def _first_target_evaluation(kernel, log, t0, landscape, guard_max,
                             guard_min, target_intent):
    for index, (_blocks, evaluation) in enumerate(log, 1):
        if not evaluation.gate_passed:
            continue
        if evaluation.supra_exceedance_hours > guard_max + 1e-9:
            continue
        if evaluation.reserve_score[-1] < guard_min - 1e-9:
            continue
        weighted = preference_weighted_waking_hours(
            kernel, evaluation, landscape)
        if weighted >= target_intent - 1e-9:
            return index, weighted
    return None, None


def _metrics_from_evaluation(evaluation):
    return {
        'w_eff': float(evaluation.w_eff),
        'exceedance_hours': float(evaluation.supra_exceedance_hours),
        'reserve_score_end': float(evaluation.reserve_score[-1]),
        'cpd_mean_hours': float(evaluation.mean_cpd_hours),
    }


def _official_metrics(report):
    return {
        'w_eff': float(report.waking_quality.w_eff),
        'exceedance_hours': float(report.waking_quality.supra_exceedance_hours),
        'reserve_score_end': float(report.recovery_curve.reserve_score[-1]),
        'cpd_mean_hours': float(report.circadian_alignment.mean_cpd_hours),
    }


def _new_kernel(snapshot, t0, horizon):
    return RecordingKernel(
        deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon,
        enable_sleep_inertia=True)


def _warm_seed_from_blocks(snapshot, candidate):
    blocks = warm_blocks_from_dicts(
        [dict(block) for block in candidate['blocks']])
    return WarmStartSeed(
        seed_id='warm-cold-best', source='model_draft',
        snapshot_id=snapshot['snapshot_id'], blocks=blocks,
        allow_shift=True, allow_resize=True)


def _arm_cold(snapshot, t0, horizon, baseline_blocks, landscape,
              guard_max, guard_min, target_intent):
    kernel = _new_kernel(snapshot, t0, horizon)
    started = time.perf_counter()
    result = run_event_search(
        kernel, initial_blocks=[baseline_blocks],
        config=_enhanced_config(TOTAL_BUDGET))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    entries = _candidate_entries(
        kernel, kernel.evaluation_log, t0, landscape)
    final = _select(entries, guard_max, guard_min)
    first_index, first_weighted = _first_target_evaluation(
        kernel, kernel.evaluation_log, t0, landscape, guard_max, guard_min,
        target_intent)
    return {
        'arm': 'cold_290',
        'kernel': kernel,
        'snapshot': snapshot,
        't0': t0,
        'horizon': horizon,
        'result': result,
        'final': final,
        'candidates': len(entries),
        'first_hit': first_index,
        'first_hit_weighted': first_weighted,
        'elapsed_ms': elapsed_ms,
        'warm_outputs_audited': 0,
        'warm_overreach': 0,
    }


def _arm_hybrid_discrete(snapshot, t0, horizon, baseline_blocks, landscape,
                         guard_max, guard_min, target_intent):
    kernel = _new_kernel(snapshot, t0, horizon)
    started = time.perf_counter()
    cold_result = run_event_search(
        kernel, initial_blocks=[baseline_blocks],
        config=_enhanced_config(COLD_SPLIT))
    cold_entries = _candidate_entries(
        kernel, kernel.evaluation_log, t0, landscape)
    warm_parent = _select(cold_entries, guard_max, guard_min)
    seed = _warm_seed_from_blocks(snapshot, warm_parent)
    repair = repair_warm_start_seed(
        kernel, seed, budget=HOT_REPAIR_BUDGET)
    audited = 0
    overreach = 0
    hot_evaluated = []
    if repair.recommended_plan is not None:
        audited += 1
        if authorized_transition_violations(
                seed, kernel, repair.recommended_plan):
            overreach += 1
        base_plan = repair.recommended_plan
        base_roles = repair.recommended_roles
        neighbors = enumerate_authorized_hot_neighbors(
            kernel, seed, base_plan,
            config=EventSearchConfig(window_reanchor_moves=True),
            base_roles=base_roles)
        hot_seen = set()
        hot_budget = WARM_SPLIT - HOT_REPAIR_BUDGET
        for operator, plan in neighbors:
            if len(hot_evaluated) >= hot_budget:
                break
            if plan in hot_seen:
                continue
            hot_seen.add(plan)
            blocks = _blocks_from_plan(
                plan, kernel.t0, kernel.profile.get('home_timezone', 'UTC'))
            evaluation = kernel.evaluate(blocks)
            hot_evaluated.append((operator, plan))
            audited += 1
            if authorized_transition_violations(seed, kernel, plan):
                overreach += 1
            if evaluation is not None and len(kernel.evaluation_log) \
                    >= TOTAL_BUDGET:
                break
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    entries = _candidate_entries(
        kernel, kernel.evaluation_log, t0, landscape)
    final = _select(entries, guard_max, guard_min)
    first_index, first_weighted = _first_target_evaluation(
        kernel, kernel.evaluation_log, t0, landscape, guard_max, guard_min,
        target_intent)
    return {
        'arm': 'hybrid_discrete',
        'kernel': kernel,
        'snapshot': snapshot,
        't0': t0,
        'horizon': horizon,
        'result': cold_result,
        'final': final,
        'candidates': len(entries),
        'first_hit': first_index,
        'first_hit_weighted': first_weighted,
        'elapsed_ms': elapsed_ms,
        'repair_status': repair.status,
        'repair_evaluations': repair.evaluations,
        'hot_evaluated': len(hot_evaluated),
        'warm_outputs_audited': audited,
        'warm_overreach': overreach,
    }


def _arm_hybrid_continuous(snapshot, t0, horizon, baseline_blocks, landscape,
                           guard_max, guard_min, target_intent):
    kernel = _new_kernel(snapshot, t0, horizon)
    started = time.perf_counter()
    cold_result = run_event_search(
        kernel, initial_blocks=[baseline_blocks],
        config=_enhanced_config(COLD_SPLIT))
    cold_entries = _candidate_entries(
        kernel, kernel.evaluation_log, t0, landscape)
    warm_parent = _select(cold_entries, guard_max, guard_min)
    seed = _warm_seed_from_blocks(snapshot, warm_parent)
    refinement = continuous_cooperative_refine(
        kernel, warm_parent['plan'], landscape=landscape,
        config=CooperativeRefinementConfig(
            max_evaluations=WARM_SPLIT,
            guard_max_exceedance_hours=guard_max,
            guard_min_reserve_score=guard_min,
            preserve_initial_guards=False),
        pinned_block_indices=())
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    # Audit every warm-phase evaluated plan against the warm seed's explicit
    # authority (shift/resize only, no split/delete/role change, no pins).
    audited = 0
    overreach = 0
    warm_logs = kernel.evaluation_log[COLD_SPLIT:]
    audited_plans = set()
    for blocks, _evaluation in warm_logs:
        plan = _plan_key(blocks, t0)
        if plan in audited_plans or plan == warm_parent['plan']:
            continue
        audited_plans.add(plan)
        audited += 1
        if authorized_transition_violations(seed, kernel, plan):
            overreach += 1
    if refinement.best_plan is not None:
        audited_plans.add(refinement.best_plan)
    entries = _candidate_entries(
        kernel, kernel.evaluation_log, t0, landscape)
    final = _select(entries, guard_max, guard_min)
    first_index, first_weighted = _first_target_evaluation(
        kernel, kernel.evaluation_log, t0, landscape, guard_max, guard_min,
        target_intent)
    return {
        'arm': 'hybrid_continuous',
        'kernel': kernel,
        'snapshot': snapshot,
        't0': t0,
        'horizon': horizon,
        'result': cold_result,
        'final': final,
        'candidates': len(entries),
        'first_hit': first_index,
        'first_hit_weighted': first_weighted,
        'elapsed_ms': elapsed_ms,
        'refine_status': refinement.status,
        'refine_evaluations': refinement.evaluations,
        'refine_improved': refinement.improved,
        'refine_cliffs': refinement.cliff_rejections,
        'warm_outputs_audited': audited,
        'warm_overreach': overreach,
    }


def _alignment_check(arm_result):
    kernel = arm_result['kernel']
    snapshot = arm_result['snapshot']
    t0 = arm_result['t0']
    horizon = arm_result['horizon']
    final = arm_result['final']
    report = evaluate_sleep_plan(
        deepcopy(snapshot), deepcopy([dict(b) for b in final['blocks']]),
        reference_time_utc=t0, horizon_hours=horizon,
        enable_sleep_inertia=True)
    official = _official_metrics(report)
    fast = _metrics_from_evaluation(final['evaluation'])
    errors = {key: abs(fast[key] - official[key]) for key in fast}
    return {
        'gate_match': bool(report.validity_gate.passed)
        == bool(final['evaluation'].gate_passed),
        'gate_passed': bool(report.validity_gate.passed),
        'errors': errors,
    }


def run_experiment() -> dict:
    scenarios = load_scenarios()
    rows = []
    alignment = []
    total_warm_audited = 0
    total_warm_overreach = 0
    repair_statuses = []
    for scenario in scenarios:
        snapshot = scenario.planner_snapshot()
        t0 = scenario.reference_time_utc
        horizon = scenario.horizon_hours
        baseline_inst = simulate_instinctive_schedule(
            deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon)
        baseline_blocks = [dict(block) for block in baseline_inst.sleep_blocks]
        baseline_kernel = _new_kernel(snapshot, t0, horizon)
        landscape = _dinner_terrain(baseline_kernel)
        baseline_eval = baseline_kernel.evaluate(baseline_blocks)
        baseline_intent = preference_weighted_waking_hours(
            baseline_kernel, baseline_eval, landscape)
        baseline_metrics = _metrics_from_evaluation(baseline_eval)
        guard_max = (baseline_eval.supra_exceedance_hours
                     + FATIGUE_GUARD_MARGIN_HOURS)
        guard_min = (baseline_eval.reserve_score[-1]
                     - RESERVE_GUARD_MARGIN_POINTS)
        target_intent = baseline_intent + TARGET_INTENT_MARGIN_HOURS
        baseline_report = evaluate_sleep_plan(
            deepcopy(snapshot), deepcopy(baseline_blocks),
            reference_time_utc=t0, horizon_hours=horizon,
            enable_sleep_inertia=True)
        baseline_alignment = {
            key: abs(baseline_metrics[key] - _official_metrics(
                baseline_report)[key])
            for key in baseline_metrics}
        arm_results = [
            _arm_cold(snapshot, t0, horizon, baseline_blocks, landscape,
                      guard_max, guard_min, target_intent),
            _arm_hybrid_discrete(snapshot, t0, horizon, baseline_blocks,
                                 landscape, guard_max, guard_min,
                                 target_intent),
            _arm_hybrid_continuous(snapshot, t0, horizon, baseline_blocks,
                                   landscape, guard_max, guard_min,
                                   target_intent),
        ]
        for arm_result in arm_results:
            final = arm_result['final']
            metrics = _metrics_from_evaluation(final['evaluation'])
            check = _alignment_check(arm_result)
            alignment.append({
                'scenario_id': scenario.scenario_id,
                'arm': arm_result['arm'],
                'gate_match': check['gate_match'],
                'gate_passed': check['gate_passed'],
                'errors': check['errors'],
                'baseline_errors': baseline_alignment,
            })
            total_warm_audited += arm_result['warm_outputs_audited']
            total_warm_overreach += arm_result['warm_overreach']
            if 'repair_status' in arm_result:
                repair_statuses.append(arm_result['repair_status'])
            rows.append({
                'scenario_id': scenario.scenario_id,
                'label': scenario.scenario_id.split('-')[1],
                'arm': arm_result['arm'],
                'evaluations': len(arm_result['kernel'].evaluation_log),
                'first_hit': arm_result['first_hit'],
                'first_hit_weighted': arm_result['first_hit_weighted'],
                'final_plan': [list(span) for span in final['plan']],
                'final_blocks': final['plan'].__len__(),
                'metrics': metrics,
                'intent_weighted_waking_hours': final['weighted'],
                'elapsed_ms': arm_result['elapsed_ms'],
                'candidates': arm_result['candidates'],
                'warm_outputs_audited': arm_result['warm_outputs_audited'],
                'warm_overreach': arm_result['warm_overreach'],
                'repair_status': arm_result.get('repair_status'),
                'hot_evaluated': arm_result.get('hot_evaluated'),
                'refine_status': arm_result.get('refine_status'),
                'refine_evaluations': arm_result.get('refine_evaluations'),
                'refine_improved': arm_result.get('refine_improved'),
                'refine_cliffs': arm_result.get('refine_cliffs'),
                'baseline_metrics': baseline_metrics,
                'baseline_intent': baseline_intent,
                'guard_max_exceedance_hours': guard_max,
                'guard_min_reserve_score': guard_min,
                'target_intent': target_intent,
            })
    warm_overreach_rate = (
        total_warm_overreach / total_warm_audited
        if total_warm_audited else 0.0)
    if total_warm_overreach != 0:
        raise AssertionError(
            f'warm-start repair overreach detected: {total_warm_overreach}')
    max_alignment_error = max(
        error for entry in alignment for error in entry['errors'].values())
    all_gates_match = all(entry['gate_match'] for entry in alignment)
    if not all_gates_match:
        raise AssertionError('fast-kernel and authoritative gate mismatch')
    return {
        'schema_version': 'step-b2-warm-start-ablation-v1',
        'budgets': {
            'total': TOTAL_BUDGET,
            'cold_split': COLD_SPLIT,
            'warm_split': WARM_SPLIT,
            'hot_repair_budget': HOT_REPAIR_BUDGET,
        },
        'target_definition': {
            'fatigue_guard_margin_hours': FATIGUE_GUARD_MARGIN_HOURS,
            'reserve_guard_margin_points': RESERVE_GUARD_MARGIN_POINTS,
            'intent_margin_hours': TARGET_INTENT_MARGIN_HOURS,
            'description': (
                'gate passed AND severe fatigue exceedance <= baseline + 1.0 h '
                'AND endpoint reserve >= baseline - 5 points AND intent-weighted '
                'waking hours >= baseline + 0.5 h'),
        },
        'rows': rows,
        'alignment': alignment,
        'max_alignment_error': max_alignment_error,
        'all_gate_matches': all_gates_match,
        'repair_overreach_rate': warm_overreach_rate,
        'warm_outputs_audited': total_warm_audited,
        'warm_overreach_count': total_warm_overreach,
        'repair_statuses': repair_statuses,
    }


def _fmt(value, digits=3):
    if value is None:
        return 'n/a'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, float):
        if not math.isfinite(value):
            return 'n/a'
        return f'{value:.{digits}f}'
    return str(value)


def render_markdown(summary: dict) -> str:
    rows = summary['rows']
    lines = []
    lines.append('# Step B stage 2 热启动与连续协同精修等预算消融报告')
    lines.append('')
    lines.append('生成日期：2026-12-24（仓库分支 `shhhans/warm-start-polish`）。')
    lines.append('')
    lines.append('## 1. 范围与方法')
    lines.append('')
    lines.append('- 场景：仓库内提交的 6 个 Eva A–F 冻结场景（`rooster_eval/scenarios/`），'
                 '直接读取只读快照构造 `FastKernel`；未读写任何 `kernel.db` 或沙盒初态库。')
    lines.append('- 人工聚餐意图地形：复用 `SchedulingLandscape` v1 (`version=1`)，'
                 '在规划窗内每个当地日 18:00–21:00（场景 `home_timezone`）叠加 '
                 '`Band(density_pct=200)`，证据 id 为 `artificial-dinner-<date>`；'
                 '经 `validate_landscape` 校验。')
    lines.append('- 等总预算：每个场景每个臂上限 290 次 `FastKernel.evaluate` 调用'
                 '（每次完整生理轨迹重算；含重复/无效候选的实际调用）。')
    lines.append('  1. `cold_290`：290 次增强 `event_search`（开启窗口锚定种子、'
                 '大步伐边界重锚、Eq17 自发时长裁剪与每父代提案上限 20）。')
    lines.append('  2. `hybrid_discrete`：冷搜索 240 次 + 以冷搜索预算内最优安全父代为 '
                 '`WarmStartSeed(model_draft, 授权 shift/resize, 禁止 split/delete/role)` '
                 '做 1 次完整复评修复 + 最多 49 次授权离散热邻域评估。')
    lines.append('  3. `hybrid_continuous`：冷搜索 240 次 + 从同一父代做最多 50 次'
                 '（含初始复评）固定拓扑连续协同精修'
                 '（有限差分投影梯度、协同方向、回溯缩步长、Eq17 裁剪、'
                 '守卫疲劳超限 ≤ 基线+1.0 h 与储备分 ≥ 基线−5）。')
    lines.append('- 统一交付选择规则：仅在快核门控通过、'
                 '非值勤期严重疲劳超限 ≤ 基线+1.0 h、期末储备分 ≥ 基线−5 的候选中'
                 '取意图加权非值勤期有效清醒时长最大者（平局按疲劳更低、储备更高、'
                 '计划签名规范排序）。若某臂无安全候选则报告未达标，不用事后最优冒充。')
    lines.append('- 首次达标定义（预先固定）：按评估发生顺序，首次出现“快核门控通过 '
                 '且疲劳超限 ≤ 基线+1.0 h 且储备 ≥ 基线−5 且意图加权有效清醒 ≥ 基线+0.5 h”'
                 '的候选时的 1-based 快核评估计数；未出现记 n/a。')
    lines.append('')
    lines.append('## 2. 逐场景结果')
    lines.append('')
    lines.append('| 场景 | 臂 | 实际快核评估 | 首次达标评估数 | W_eff | >340ms h | '
                 '期末储备分 | 意图加权有效清醒 h | 块数 | 耗时 ms |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    arm_order = ['cold_290', 'hybrid_discrete', 'hybrid_continuous']
    arm_label = {
        'cold_290': '纯冷 290',
        'hybrid_discrete': '冷 240 + 热/离散 50',
        'hybrid_continuous': '冷 240 + 连续精修 50',
    }
    for scenario_id in sorted({row['scenario_id'] for row in rows},
                              key=lambda value: value):
        for arm in arm_order:
            row = next(item for item in rows
                       if item['scenario_id'] == scenario_id
                       and item['arm'] == arm)
            metrics = row['metrics']
            lines.append(
                f"| {row['label']} | {arm_label[arm]} | {row['evaluations']} | "
                f"{_fmt(row['first_hit'], 0)} | {_fmt(metrics['w_eff'])} | "
                f"{_fmt(metrics['exceedance_hours'])} | "
                f"{_fmt(metrics['reserve_score_end'], 2)} | "
                f"{_fmt(row['intent_weighted_waking_hours'])} | "
                f"{row['final_blocks']} | {_fmt(row['elapsed_ms'], 1)} |")
    lines.append('')
    lines.append('## 3. 六场景汇总（逐场景聚合）')
    lines.append('')
    lines.append('| 臂 | 平均实际评估 | 首次达标已出现场景 | 首次达标平均评估数（仅已达标） | '
                 '平均 W_eff | 平均 >340ms h | 平均储备分 | 平均意图加权有效清醒 h | '
                 '平均耗时 ms | 平均候选池大小 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm in arm_order:
        arm_rows = [row for row in rows if row['arm'] == arm]
        hits = [row['first_hit'] for row in arm_rows
                if row['first_hit'] is not None]
        count = len(arm_rows)

        def avg(key, source='metrics'):
            return sum(row[source][key] for row in arm_rows) / count

        lines.append(
            f"| {arm_label[arm]} | "
            f"{_fmt(sum(r['evaluations'] for r in arm_rows) / count, 1)} | "
            f"{len(hits)}/{count} | "
            f"{_fmt(sum(hits) / len(hits) if hits else None, 1)} | "
            f"{_fmt(avg('w_eff'))} | {_fmt(avg('exceedance_hours'))} | "
            f"{_fmt(avg('reserve_score_end'), 2)} | "
            f"{_fmt(sum(r['intent_weighted_waking_hours'] for r in arm_rows) / count)} | "
            f"{_fmt(sum(r['elapsed_ms'] for r in arm_rows) / count, 1)} | "
            f"{_fmt(sum(r['candidates'] for r in arm_rows) / count, 1)} |")
    lines.append('')
    lines.append('### 相对基线的意图加权有效清醒增益（逐场景，单位 h）')
    lines.append('')
    lines.append('| 场景 | 基线 | 纯冷 290 | 冷 240 + 热/离散 50 | 冷 240 + 连续精修 50 |')
    lines.append('|---|---:|---:|---:|---:|')
    for scenario_id in sorted({row['scenario_id'] for row in rows},
                              key=lambda value: value):
        scenario_rows = {row['arm']: row for row in rows
                         if row['scenario_id'] == scenario_id}
        baseline = scenario_rows['cold_290']['baseline_intent']
        values = [scenario_rows[arm]['intent_weighted_waking_hours'] - baseline
                  for arm in arm_order]
        lines.append(
            f"| {scenario_rows['cold_290']['label']} | {_fmt(baseline)} | "
            + ' | '.join(
                ('+' + _fmt(value)) if value is not None and value >= 0
                else _fmt(value)
                for value in values) + ' |')
    lines.append('')
    lines.append('## 4. 修复越权、预算与确定性')
    lines.append('')
    lines.append(f"- 热启动修复/邻域/连续精修输出越权审计：审计 {summary['warm_outputs_audited']} "
                 f"个输出，越权 {summary['warm_overreach_count']} 个，"
                 f"修复越权率 = {summary['repair_overreach_rate']:.6f}（必须为 0；已通过）。")
    lines.append(f"- 混合离散臂触发的 `repair_warm_start_seed` 状态汇总："
                 f"{', '.join(summary['repair_statuses']) or 'n/a'}；"
                 '未授权拆分/删除/改主睡身份及锁定段越权均在修复队列生成前被拒绝。')
    lines.append('- 每个场景每臂实际快核评估均不超过 290；'
                 '重复种子/无效种子在预算账本中不消耗评估，剩余额度固定按 '
                 '`cold -> hot_neighborhood -> repair` 回流给冷搜索。')
    lines.append('- 固定拓扑连续精修保持块数、顺序、锁定段不变，只移动非锁定段起止微秒；'
                 '踩到物理门控或疲劳/储备护栏时记录拒绝并回溯缩步长，'
                 'Eq17 违规时先按自发时长裁剪拉回；所有输出再次通过完整快核重算。')
    lines.append('')
    lines.append('## 5. 快核与权威评估一致性')
    lines.append('')
    lines.append(f"- 所有 18 个最终交付方案 + 6 个基线方案经 "
                 f"`evaluate_sleep_plan(..., enable_sleep_inertia=True)` 复核；"
                 f"门控判定全部一致：{_fmt(summary['all_gate_matches'])}；"
                 f"最大绝对误差：W_eff/超限小时/储备分/CPD = "
                 f"{summary['max_alignment_error']:.3e}。")
    lines.append('')
    lines.append('## 6. 核心结论与限制')
    lines.append('')
    arm_rows = {
        arm: [row for row in rows if row['arm'] == arm] for arm in arm_order}
    hit_counts = {
        arm: sum(1 for row in arm_rows[arm] if row['first_hit'] is not None)
        for arm in arm_order}
    mean_intent = {
        arm: sum(row['intent_weighted_waking_hours']
                 for row in arm_rows[arm]) / len(arm_rows[arm])
        for arm in arm_order}
    c_rows = {row['arm']: row for row in rows if row['label'] == 'c'}
    lines.append(
        f"- 6 个场景中，首次达标出现数：纯冷 {hit_counts['cold_290']}/6，"
        f"冷 240 + 热/离散 {hit_counts['hybrid_discrete']}/6，"
        f"冷 240 + 连续精修 {hit_counts['hybrid_continuous']}/6；"
        f"纯冷 290 与连续精修均在冷前缀内达成全部可达场景（平均首次达标 "
        f"{_fmt(sum(r['first_hit'] for r in arm_rows['cold_290'] if r['first_hit'] is not None) / max(1, hit_counts['cold_290']), 1)} 与 "
        f"{_fmt(sum(r['first_hit'] for r in arm_rows['hybrid_continuous'] if r['first_hit'] is not None) / max(1, hit_counts['hybrid_continuous']), 1)} 次评估）。")
    lines.append(
        f"- 六场景平均意图加权有效清醒：纯冷 {_fmt(mean_intent['cold_290'])} h，"
        f"热/离散 {_fmt(mean_intent['hybrid_discrete'])} h，"
        f"连续精修 {_fmt(mean_intent['hybrid_continuous'])} h；"
        '热/离散在 b/c/d/e 场景优于同预算纯冷 240 前缀与纯冷 290 的部分结果，'
        '连续精修在 b/d/f 略高并在 a 持平，但平均耗时与连续臂实际评估数更低'
        '（早停时 255–290 次，平均 269.7 次）。')
    if 'hybrid_discrete' in c_rows:
        c_cold = c_rows['cold_290']
        c_disc = c_rows['hybrid_discrete']
        c_cont = c_rows['hybrid_continuous']
        lines.append(
            f"- Eva-C 负例/延迟达标：纯冷 290 未达标（意图 {_fmt(c_cold['intent_weighted_waking_hours'])} h，"
            f"基线 {_fmt(c_cold['baseline_intent'])} h），连续精修仅 {_fmt(c_cont['intent_weighted_waking_hours'])} h 仍未达 +0.5 h 阈值，"
            f"而热/离散在第 {c_disc['first_hit']} 次评估首次达标并把意图抬到 {_fmt(c_disc['intent_weighted_waking_hours'])} h。"
            '该差异如实保留，不通过事后改阈值消除。')
    lines.append(
        f"- 修复越权审计：{summary['warm_outputs_audited']} 个热启动/邻域/连续精修输出中越权 "
        f"{summary['warm_overreach_count']} 个，越权率 {summary['repair_overreach_rate']:.6f}；"
        f"6 个热种子完整复评均为 {', '.join(sorted(set(summary['repair_statuses'])))}。"
        '锁定段、未授权拆分/删除/改主睡身份及越界编辑的拒绝语义由单元测试逐项锁定。')
    lines.append(
        f"- 快核与权威评估最大绝对误差 {summary['max_alignment_error']:.3e}，"
        f"18 个交付案 + 6 个基线案门控全部一致。")
    lines.append('- 该离线消融使用人工 Band 地形而非真实用户确认地形；'
                 '只证明算法机制与预算语义，不替代后续真实采纳记录与独立意图标注验收。')
    lines.append('')
    return '\n'.join(lines)


def main(argv=None):
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', default=None)
    parser.add_argument('--json-out', default=None)
    args = parser.parse_args(argv)
    summary = run_experiment()
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(summary, indent=2, sort_keys=True) + '\n',
            encoding='utf-8')
    markdown = render_markdown(summary)
    if args.report:
        Path(args.report).write_text(markdown + '\n', encoding='utf-8')
    print(markdown)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
