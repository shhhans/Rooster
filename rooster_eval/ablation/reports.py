"""Evaluation reports: 3 primary views + 3 robustness/diagnostic views.

Machine-readable JSON (``build_report``) and human-readable Markdown
(``render_markdown``), aligned with the parent spec (#9):

1. **Gate Raw Pass Rate** -- fraction of native arm outputs passing the Layer 2
   Strict Validity Gate with structured ``failure_kind`` / reason-code
   breakdown;
2. **Full Suite with Instinctive Fallback** -- gate-failing outputs replaced by
   the scenario's Instinctive Sleeper plan so every arm is compared over the
   exact same full denominator (plus the Instinctive 15/30 min SOL-trigger
   sensitivity rows);
3. **Common Valid Subset** -- direct comparison restricted to
   scenario/sample positions where all compared arms pass natively
   (``n = 0`` is reported gracefully, never crashes or divides by zero);
4. **Realized-Sleep Sensitivity** -- all plans re-evaluated with Layer 2's
   realized-sleep sensitivity mode and rank consistency vs the planned view;
5. **24 h Tail Extension** -- a candidate-independent 24 h Instinctive
   recovery tail appended at ``t0 + 120 h -> t0 + 144 h`` and the 144 h
   combined trajectory re-evaluated (anti end-of-horizon-gaming view);
6. **Duty-Adjacent Short Main-Sleep Fragment Counter** -- prevalence of
   ``1.0-1.7 h`` main-sleep blocks waking ``< 15 min`` before Duty (pure
   diagnostic statistics for the future Layer 2 gate cleanup; no gate rule
   changes in this slice).
"""
import math

METRIC_KEYS = ('w_eff', 'd_bar_end', 'supra_exceedance_hours', 'supra_auc_ms_hours',
               'pvt_mean_rt_ms', 'pvt_p95_rt_ms', 'cpd_mean_hours', 'reserve_score_end')

FRAGMENT_DEFINITION = ('main-sleep blocks of 1.0-1.7 h (inclusive, 60-102 min) whose wake '
                       'lies < 15 min before the next Duty start; diagnostic only, never '
                       'a gate rule (Issue #24)')


def _mean(values):
    numbers = [value for value in values if isinstance(value, (int, float))
               and not isinstance(value, bool)]
    return sum(numbers) / len(numbers) if numbers else None


def _aggregate(rows) -> dict:
    return {key: _mean([row.get(key) for row in rows]) for key in METRIC_KEYS}


def _round_metrics(metrics):
    return {key: (None if value is None else round(value, 6))
            for key, value in metrics.items()}


def _records_by_arm(records, arms):
    return {arm: [record for record in records if record.arm == arm] for arm in arms}


def _gate_view(records, arms):
    view = {}
    for arm, rows in _records_by_arm(records, arms).items():
        failure_kinds = {}
        reason_codes = {}
        for record in rows:
            if record.failure_kind:
                failure_kinds[record.failure_kind] = failure_kinds.get(record.failure_kind, 0) + 1
            for code in record.failure_reasons:
                reason_codes[code] = reason_codes.get(code, 0) + 1
        passed = sum(1 for record in rows if record.native_valid)
        total = len(rows)
        per_scenario = {}
        for record in rows:
            cell = per_scenario.setdefault(record.scenario_id, {'total': 0, 'passed': 0})
            cell['total'] += 1
            cell['passed'] += 1 if record.native_valid else 0
        view[arm] = {'total': total, 'passed': passed,
                     'pass_rate': (passed / total) if total else None,
                     'failure_kinds': failure_kinds, 'failure_reason_codes': reason_codes,
                     'per_scenario': per_scenario}
    return view


def _fallback_view(records, arms, sensitivity):
    arm_rows = {}
    for arm, rows in _records_by_arm(records, arms).items():
        per_scenario = {}
        for record in rows:
            per_scenario.setdefault(record.scenario_id, []).append(record.metrics_120)
        arm_rows[arm] = {
            'denominator': len(rows),
            'fallback_used': sum(1 for record in rows if record.used_fallback),
            'metrics': _round_metrics(_aggregate([record.metrics_120 for record in rows])),
            'per_scenario': {scenario_id: _round_metrics(_aggregate(rows))
                             for scenario_id, rows in per_scenario.items()},
        }
    sensitivity_rows = {}
    for trigger, rows in _sensitivity_rows(sensitivity).items():
        sensitivity_rows[trigger] = {'metrics': _round_metrics(_aggregate(rows)),
                                     'scenarios': len(rows)}
    return {'arms': arm_rows, 'instinctive_sensitivity': sensitivity_rows,
            'note': 'gate-failing native plans are replaced by the scenario Instinctive '
                    'Sleeper plan (30 min SOL trigger) before comparison'}


def _sensitivity_rows(sensitivity):
    rows = {}
    for scenario_rows in sensitivity.values():
        for trigger, entry in scenario_rows.items():
            rows.setdefault(trigger, []).append(entry['metrics'])
    return rows


def _common_subset_keys(records, arms):
    by_position = {}
    for record in records:
        by_position.setdefault((record.scenario_id, record.sample_index), {})[record.arm] = record
    return [position for position, per_arm in by_position.items()
            if all(arm in per_arm and per_arm[arm].native_valid for arm in arms)]


def _subset_view(records, arms):
    keys = _common_subset_keys(records, arms)
    arm_rows = {}
    for arm, rows in _records_by_arm(records, arms).items():
        selected = [record for record in rows
                    if (record.scenario_id, record.sample_index) in set(keys)]
        arm_rows[arm] = {'n': len(selected),
                         'metrics': _round_metrics(_aggregate([record.metrics_120
                                                               for record in selected]))}
    per_scenario = {}
    for scenario_id, _sample in keys:
        per_scenario[scenario_id] = per_scenario.get(scenario_id, 0) + 1
    return {'n': len(keys), 'scenarios': per_scenario, 'arms': arm_rows,
            'note': 'restricted to scenario/sample positions where every compared arm '
                    'passes the Strict Validity Gate natively; n = 0 is reported as such'}


def kendall_tau_b(xs, ys):
    """Kendall tau-b with tie correction; ``None`` when the denominator is 0."""
    pair_count = len(xs) * (len(xs) - 1) / 2.0
    if pair_count <= 0:
        return None
    concordant = discordant = tie_x = tie_y = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dx = _sign(xs[i] - xs[j])
            dy = _sign(ys[i] - ys[j])
            if dx == 0 and dy == 0:
                tie_x += 1
                tie_y += 1
            elif dx == 0:
                tie_x += 1
            elif dy == 0:
                tie_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt((pair_count - tie_x) * (pair_count - tie_y))
    if denominator <= 0:
        return None
    return (concordant - discordant) / denominator


def _sign(value):
    return (value > 0) - (value < 0)


def _arm_scores(records, arms, metric_of):
    """Per scenario: mean metric per arm plus the ranking derived from it."""
    scores = {}
    for scenario_id in sorted({record.scenario_id for record in records}):
        means = {}
        for arm in arms:
            rows = [record for record in records
                    if record.arm == arm and record.scenario_id == scenario_id]
            means[arm] = _mean([metric_of(record) for record in rows])
        scores[scenario_id] = means
    rankings = {scenario_id: sorted(arms, key=lambda arm: (-(means[arm]
                                                           if means[arm] is not None
                                                           else -math.inf), arm))
                for scenario_id, means in scores.items()}
    return rankings, scores


def _rank_consistency(records, arms, planned_metric, realized_metric):
    planned, planned_scores = _arm_scores(records, arms, planned_metric)
    realized, realized_scores = _arm_scores(records, arms, realized_metric)
    per_scenario = {}
    consistent = 0
    for scenario_id in planned:
        # tau-b on arm-aligned score vectors (never rank positions, which are
        # both descending by construction)
        xs = [planned_scores[scenario_id][arm] for arm in arms]
        ys = [realized_scores[scenario_id][arm] for arm in arms]
        tau = None if any(value is None for value in xs + ys) \
            else kendall_tau_b(xs, ys)
        identical = planned[scenario_id] == realized[scenario_id]
        consistent += 1 if identical else 0
        per_scenario[scenario_id] = {'planned_ranking': planned[scenario_id],
                                     'realized_ranking': realized[scenario_id],
                                     'kendall_tau_b': None if tau is None else round(tau, 6),
                                     'identical': identical}
    return {'per_scenario': per_scenario,
            'identical_scenarios': consistent,
            'total_scenarios': len(planned)}


def _realized_view(records, arms):
    arm_rows = {}
    for arm, rows in _records_by_arm(records, arms).items():
        realized = [record.realized_metrics_120 or {} for record in rows]
        arm_rows[arm] = {'denominator': len(rows),
                         'metrics': _round_metrics(_aggregate(realized))}
    consistency = _rank_consistency(records, arms,
                                    lambda record: record.metrics_120.get('w_eff'),
                                    lambda record: (record.realized_metrics_120 or {})
                                    .get('w_eff'))
    return {'arms': arm_rows, 'rank_consistency': consistency,
            'note': 'every full-suite plan (fallback included) is re-evaluated with the '
                    'realized-sleep sensitivity mode enabled'}


def _tail_view(records, arms, scenarios_meta):
    tail_by_scenario = {row['scenario_id']: row for row in scenarios_meta}
    arm_rows = {}
    for arm, rows in _records_by_arm(records, arms).items():
        arm_rows[arm] = {'denominator': len(rows),
                         'metrics_144h': _round_metrics(
                             _aggregate([record.metrics_144 or {} for record in rows]))}
    consistency = _rank_consistency(records, arms,
                                    lambda record: record.metrics_120.get('w_eff'),
                                    lambda record: (record.metrics_144 or {}).get('w_eff'))
    return {'arms': arm_rows, 'rank_consistency': consistency,
            'tail_by_scenario': {scenario_id: {'tail_block_count': row['tail_block_count'],
                                               'tail_failure_kind': row['tail_failure_kind']}
                                 for scenario_id, row in tail_by_scenario.items()},
            'note': 'a candidate-independent 24 h Instinctive recovery tail (30 min SOL '
                    'trigger) is appended at t0+120h -> t0+144h and the combined 144 h '
                    'trajectory re-evaluated, so end-of-horizon all-nighters cannot game '
                    'the ranking'}


def _fragment_view(records, arms):
    arm_rows = {}
    for arm, rows in _records_by_arm(records, arms).items():
        per_scenario = {}
        for record in rows:
            per_scenario.setdefault(record.scenario_id, 0)
            per_scenario[record.scenario_id] += len(record.fragment_events)
        arm_rows[arm] = {'total_fragments': sum(len(record.fragment_events)
                                                for record in rows),
                         'samples_with_fragments': sum(1 for record in rows
                                                       if record.fragment_events),
                         'denominator': len(rows),
                         'per_scenario': per_scenario}
    return {'arms': arm_rows, 'definition': FRAGMENT_DEFINITION,
            'note': 'counted on the arms\' native plans (before any fallback replacement); '
                    'pure diagnostic statistics, no gate rule change in this slice'}


def build_report(bundle: dict) -> dict:
    records = bundle['records']
    config = bundle['config']
    arms = list(config['arms'])
    report = {
        'schema_version': 'rooster-eval-ablation-report-v1',
        'harness_version': bundle.get('harness_version'),
        'mode': config['mode'],
        'model': bundle.get('model'),
        'config': config,
        'provider': bundle.get('provider'),
        'fingerprints': bundle.get('fingerprints'),
        # Issue #27 resume metadata: honest provenance of the merged record set.
        # ``total_trace_lines`` counts every record line in traces.jsonl,
        # including the historical lines superseded by provider_error re-runs.
        'resumed': bool(bundle.get('resumed', False)),
        'total_trace_lines': int(bundle.get('total_trace_lines',
                                            len(bundle.get('trace_lines') or []))),
        'commit_mismatch_allowed': bool(bundle.get('commit_mismatch_allowed', False)),
        'scenario_summary': bundle['scenarios'],
        'instinctive_sensitivity_per_scenario': bundle['sensitivity'],
        'views': {
            'gate_raw_pass_rate': _gate_view(records, arms),
            'full_suite_instinctive_fallback': _fallback_view(records, arms,
                                                              bundle['sensitivity']),
            'common_valid_subset': _subset_view(records, arms),
            'realized_sleep_sensitivity': _realized_view(records, arms),
            'tail_extension_24h': _tail_view(records, arms, bundle['scenarios']),
            'duty_adjacent_short_main_sleep_fragments': _fragment_view(records, arms),
        },
    }
    if bundle.get('observed_git_commits') is not None:
        report['observed_git_commits'] = list(bundle['observed_git_commits'])
    return report


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _fmt(value, digits=3):
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def _metric_row(label, metrics):
    return (f'| {label} | {_fmt(metrics.get("w_eff"))} | {_fmt(metrics.get("d_bar_end"))} | '
            f'{_fmt(metrics.get("supra_exceedance_hours"))} | '
            f'{_fmt(metrics.get("supra_auc_ms_hours"), 1)} | '
            f'{_fmt(metrics.get("pvt_mean_rt_ms"), 1)} | '
            f'{_fmt(metrics.get("pvt_p95_rt_ms"), 1)} | '
            f'{_fmt(metrics.get("cpd_mean_hours"))} | '
            f'{_fmt(metrics.get("reserve_score_end"), 1)} |')


_METRIC_HEADER = ('| arm | W_eff | D_bar end | >340ms h | AUC (ms*h) | PVT mean (ms) | '
                  'PVT p95 (ms) | CPD mean (h) | ReserveScore end |\n'
                  '|---|---|---|---|---|---|---|---|---|')


def render_markdown(report: dict) -> str:
    config = report['config']
    lines = [
        '# rooster_eval 3-Arm Offline Ablation Report (Route 2 Slice 2A, Issue #23)',
        '',
        f"- mode: `{report['mode']}`  provider: `{report.get('provider')}`  "
        f"model: `{report.get('model')}`",
        f"- arms: `{', '.join(config['arms'])}`  samples/scenario: {config['samples']}  "
        f"max_rounds (rooster_full): {config['max_rounds']}  "
        f"concurrency: {config.get('concurrency', 1)}",
        f"- harness: `{report.get('harness_version')}`  "
        f"git: `{(report.get('fingerprints') or {}).get('git_commit', 'unknown')}`",
        f"- resumed: `{report.get('resumed', False)}`  "
        f"total trace lines: {report.get('total_trace_lines', 0)}"
        + ("  (commit mismatch allowed)" if report.get('commit_mismatch_allowed') else ''),
        '',
        '## Scenario fixtures (Eva real frozen-roster 120 h windows)',
        '',
        '| scenario | reference time (t0) | route | history | history gap (h) | duties | '
        'tail duties | fallback blocks | tail blocks |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for row in report['scenario_summary']:
        lines.append(f"| {row['scenario_id']} | {row['reference_time_utc']} | "
                     f"{row.get('route_family')} | {row['history_count']} | "
                     f"{_fmt(row.get('history_gap_hours_before_t0'), 1)} | "
                     f"{row['duty_count']} | {row['tail_duty_count']} | "
                     f"{row['fallback_block_count']} | {row['tail_block_count']} |")
    lines += ['', 'History gap > 24 h means the static backup records no observed actual sleep '
              'between the last episode and t0; Layer 1 then infers wake from the last '
              'observed sleep end to the knowledge cutoff, which depresses every arm\'s '
              'starting state identically (documented normalization semantics; see the '
              'fixture provenance fields).', '']
    views = report['views']

    lines += ['', '## View 1 - Gate Raw Pass Rate (native outputs vs Strict Validity Gate)', '',
              '| arm | passed/total | pass rate | failure kinds |', '|---|---|---|---|']
    for arm, row in views['gate_raw_pass_rate'].items():
        kinds = ', '.join(f'{kind}: {count}' for kind, count in row['failure_kinds'].items()) or '-'
        lines.append(f"| {arm} | {row['passed']}/{row['total']} | {_fmt(row['pass_rate'])} | {kinds} |")

    lines += ['', '## View 2 - Full Suite with Instinctive Fallback (same denominator)', '',
              _METRIC_HEADER]
    for arm, row in views['full_suite_instinctive_fallback']['arms'].items():
        lines.append(_metric_row(f'{arm} (fallback {row["fallback_used"]}/{row["denominator"]})',
                                 row['metrics']))
    for trigger, row in views['full_suite_instinctive_fallback']['instinctive_sensitivity'].items():
        lines.append(_metric_row(f'instinctive@{trigger}min SOL', row['metrics']))

    subset = views['common_valid_subset']
    lines += ['', f'## View 3 - Common Valid Subset (n = {subset["n"]})', '', _METRIC_HEADER]
    for arm, row in subset['arms'].items():
        lines.append(_metric_row(f'{arm} (n={row["n"]})', row['metrics']))

    realized = views['realized_sleep_sensitivity']
    lines += ['', '## View 4 - Realized-Sleep Sensitivity vs Planned Ranking', '', _METRIC_HEADER]
    for arm, row in realized['arms'].items():
        lines.append(_metric_row(f'{arm} (realized)', row['metrics']))
    lines += ['', '| scenario | planned ranking | realized ranking | Kendall tau-b | identical |',
              '|---|---|---|---|---|']
    for scenario_id, row in realized['rank_consistency']['per_scenario'].items():
        lines.append(f"| {scenario_id} | {' > '.join(row['planned_ranking'])} | "
                     f"{' > '.join(row['realized_ranking'])} | "
                     f"{_fmt(row['kendall_tau_b'])} | {row['identical']} |")
    consistency = realized['rank_consistency']
    lines.append('')
    lines.append(f"Ranking identical in {consistency['identical_scenarios']}/"
                 f"{consistency['total_scenarios']} scenarios.")

    tail = views['tail_extension_24h']
    lines += ['', '## View 5 - 24 h Tail Extension (t0+120h -> t0+144h)', '', _METRIC_HEADER]
    for arm, row in tail['arms'].items():
        lines.append(_metric_row(f'{arm} (144 h)', row['metrics_144h']))
    lines += ['', '| scenario | planned (120 h) ranking | 144 h ranking | Kendall tau-b | identical |',
              '|---|---|---|---|---|']
    for scenario_id, row in tail['rank_consistency']['per_scenario'].items():
        lines.append(f"| {scenario_id} | {' > '.join(row['planned_ranking'])} | "
                     f"{' > '.join(row['realized_ranking'])} | "
                     f"{_fmt(row['kendall_tau_b'])} | {row['identical']} |")

    fragments = views['duty_adjacent_short_main_sleep_fragments']
    lines += ['', '## View 6 - Duty-Adjacent Short Main-Sleep Fragment Counter (diagnostic)', '',
              f'Definition: {fragments["definition"]}', '',
              '| arm | fragments | samples with fragments | denominator |', '|---|---|---|---|']
    for arm, row in fragments['arms'].items():
        lines.append(f"| {arm} | {row['total_fragments']} | {row['samples_with_fragments']} | "
                     f"{row['denominator']} |")
    lines += ['', '---', '',
              'Sleep-model outputs are model calculations, not clinical fatigue or '
              'fitness-for-duty judgments.', '']
    return '\n'.join(lines)
