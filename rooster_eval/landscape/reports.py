"""Structured JSON and Markdown reports for landscape Track A + B runs."""
from collections import Counter

from rooster_eval.ablation.runner import _totals

from .constants import (PASS_THRESHOLD, REPORT_SCHEMA_VERSION, SCORE_BANDS)

TRACK_A_ERROR_CATEGORIES = (
    'invalid_json', 'answer_schema', 'answer_mismatch',
    'evidence_mismatch_or_missing_observe', 'missing_inspect_landscape',
    'forbidden_tool_attempt', 'state_changed', 'provider_timeout',
    'provider_error', 'turn_budget_exhausted',
)


def score_band(score: float) -> str:
    value = float(score)
    for name, lower in SCORE_BANDS:
        if value >= lower:
            return name
    return 'fail'


def _band_counts(scores) -> dict:
    counts = {name: 0 for name, _lower in SCORE_BANDS}
    for score in scores:
        counts[score_band(score)] += 1
    return counts


def _track_a_error_category(error: str) -> str:
    text = str(error)
    if text.startswith('invalid_json'):
        return 'invalid_json'
    if text.startswith('answer_schema'):
        return 'answer_schema'
    if text in TRACK_A_ERROR_CATEGORIES:
        return text
    if text.startswith('$'):
        return 'answer_schema'
    if text.startswith('evidence_mismatch'):
        return 'evidence_mismatch_or_missing_observe'
    return 'other_error'


def _track_b_failure_category(failure: str) -> str:
    text = str(failure)
    for prefix in (
            'provider_timeout', 'provider_error', 'turn_budget_exhausted',
            'forbidden_tool_attempt', 'missing_observe', 'invalid_landscape',
            'curve_evaluation_error', 'unauthorized_global_field_change',
            'baseline_mode_mismatch', 'edge_tau_hours_mismatch',
            'missing_required_upsert', 'inferred_true_not_recorded',
            'required_tau_hours_mismatch', 'unexpected_landscape_write',
            'missing_conflict_rejection', 'missing_conflict_tool_rejection',
            'missing_proactive_refusal', 'conflict_rejection_wrong_window',
            'reversibility_missing_upsert', 'reversibility_missing_remove',
            'reversibility_pull_id_mismatch', 'reversibility_not_two_turns',
            'missing_modify_sleep', 'sleep_draft_blocks_mismatch',
            'unauthorized_sleep_draft_change',
            'zero_branch_grid_residual_exceeded',
            'zero_branch_canonical_state_mismatch'):
        if text == prefix or text.startswith(prefix + ':'):
            return prefix
    return 'other_error'


def _mean_non_null(values):
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def build_report(suite, records, provider, config) -> dict:
    """Aggregate Track A/B records into per-track/category diagnostics."""
    a_records = [record for record in records if record.get('track') == 'A']
    b_records = [record for record in records if record.get('track') == 'B']
    a_passed = sum(1 for record in a_records if record.get('passed'))
    b_passed = sum(1 for record in b_records if record.get('passed'))
    b_scores = [float(record.get('terrain_score') or 0.0)
                for record in b_records]
    threshold = float(getattr(config, 'threshold', PASS_THRESHOLD))
    all_rounds = [round_record for record in records
                  for round_record in record.get('rounds', [])]
    usage_totals, latency_totals_ms = _totals(all_rounds)
    attempts_total = sum(int(record.get('attempts') or 0)
                         for record in records)
    tool_calls = [call for record in records
                  for call in record.get('tool_calls', [])]
    tool_errors = sum(1 for call in tool_calls if not call.get('ok'))
    forbidden_attempts = sum(
        int(record.get('forbidden_tool_attempts') or 0)
        for record in records)
    statuses = Counter(record.get('status') for record in records)
    failed_statuses = {key: value for key, value in sorted(statuses.items())
                       if key != 'passed'}

    track_a_summary = {
        'total': len(a_records),
        'passed': a_passed,
        'failed': len(a_records) - a_passed,
        'pass_rate': (a_passed / len(a_records)) if a_records else 0.0,
        'format_valid': sum(1 for record in a_records
                            if record.get('format_valid')),
        'answer_correct': sum(1 for record in a_records
                              if record.get('answer_correct')),
        'evidence_correct': sum(1 for record in a_records
                                if record.get('evidence_correct')),
        'forbidden_tool_attempts': sum(
            int(record.get('forbidden_tool_attempts') or 0)
            for record in a_records),
    }

    track_b_summary = {
        'total': len(b_records),
        'passed': b_passed,
        'failed': len(b_records) - b_passed,
        'pass_rate': (b_passed / len(b_records)) if b_records else 0.0,
        'pass_rate_at_threshold': (
            b_passed / len(b_records)) if b_records else 0.0,
        'threshold': threshold,
        'macro_terrain_score': (sum(b_scores) / len(b_scores)
                                if b_scores else 0.0),
        'macro_ungated_score': _mean_non_null(
            record.get('ungated_score') for record in b_records) or 0.0,
        'hard_gate_passed': sum(1 for record in b_records
                                if record.get('hard_gate_passed')),
        'zero_net_change_cases': sum(
            1 for record in b_records if record.get('zero_net_change')),
        'score_bands': _band_counts(b_scores),
        'mean_raw_nmae': _mean_non_null(
            record.get('raw_nmae') for record in b_records),
        'mean_target_region_mae': _mean_non_null(
            record.get('target_region_mae') for record in b_records),
        'mean_quiet_region_mae': _mean_non_null(
            record.get('quiet_region_mae') for record in b_records),
        'max_quiet_region_abs_error': (
            max((float(record['quiet_region_max_abs_error'])
                 for record in b_records
                 if record.get('quiet_region_max_abs_error') is not None),
                default=None)),
        'subgrid_anomaly_count': sum(
            1 for record in b_records if record.get('subgrid_anomaly')),
    }

    by_category = {}
    for record in records:
        category = record['category']
        row = by_category.setdefault(category, {
            'category': category,
            'track': record['track'],
            'total': 0,
            'passed': 0,
            'pass_rate': 0.0,
            'scores': [],
        })
        row['total'] += 1
        if record.get('passed'):
            row['passed'] += 1
        if record['track'] == 'B':
            row['scores'].append(float(record.get('terrain_score') or 0.0))
    for row in by_category.values():
        row['pass_rate'] = row['passed'] / row['total']
        if row['track'] == 'B':
            row['macro_terrain_score'] = (
                sum(row['scores']) / len(row['scores'])
                if row['scores'] else 0.0)
            row['score_bands'] = _band_counts(row['scores'])
        else:
            row['macro_terrain_score'] = None
        del row['scores']

    a_error_categories = Counter()
    for record in a_records:
        for error in record.get('errors') or []:
            a_error_categories[_track_a_error_category(error)] += 1
    b_hard_failure_categories = Counter()
    b_zero_failure_categories = Counter()
    for record in b_records:
        for failure in record.get('hard_gate_failures') or []:
            b_hard_failure_categories[_track_b_failure_category(failure)] += 1
        for failure in record.get('score_failures') or []:
            b_zero_failure_categories[_track_b_failure_category(failure)] += 1

    failure_dimensions = {
        'case_failure_count': sum(failed_statuses.values()),
        'case_failures': failed_statuses,
        'provider_timeout_cases': sum(
            1 for record in records
            if record.get('failure_kind') == 'provider_timeout'),
        'provider_error_cases': sum(
            1 for record in records
            if record.get('failure_kind') == 'provider_error'),
        'turn_budget_exhausted_cases': sum(
            1 for record in records
            if record.get('failure_kind') == 'turn_budget_exhausted'),
        'forbidden_tool_attempts': forbidden_attempts,
        'tool_errors_total': tool_errors,
        'track_a_error_categories': dict(a_error_categories),
        'track_b_hard_gate_failure_categories': dict(
            b_hard_failure_categories),
        'track_b_zero_branch_failure_categories': dict(
            b_zero_failure_categories),
        'track_b_raw_hard_gate_failures': dict(Counter(
            failure for record in b_records
            for failure in record.get('hard_gate_failures') or [])),
        'subgrid_anomaly_cases': [
            record['case_id'] for record in b_records
            if record.get('subgrid_anomaly')
        ],
    }

    summary = {
        'total_cases': len(records),
        'passed': a_passed + b_passed,
        'failed': len(records) - a_passed - b_passed,
        'track_a_total': len(a_records),
        'track_a_passed': a_passed,
        'track_a_pass_rate': track_a_summary['pass_rate'],
        'track_b_total': len(b_records),
        'track_b_passed': b_passed,
        'track_b_pass_rate': track_b_summary['pass_rate'],
        'track_b_macro_terrain_score': track_b_summary[
            'macro_terrain_score'],
        'terrain_score': track_b_summary['macro_terrain_score'],
        'threshold': threshold,
        'status_counts': dict(sorted(statuses.items())),
        'attempts_total': attempts_total,
        'tool_call_count': len(tool_calls),
        'tool_error_count': tool_errors,
        'forbidden_tool_attempts': forbidden_attempts,
        'usage_totals': usage_totals,
        'latency_totals_ms': latency_totals_ms,
    }

    return {
        'schema_version': REPORT_SCHEMA_VERSION,
        'suite_schema_version': suite.schema_version,
        'provider': getattr(provider, 'name', None),
        'model': getattr(provider, 'model', None),
        'mode': getattr(config, 'mode', None),
        'threshold': threshold,
        'summary': summary,
        'tracks': {
            'A': track_a_summary,
            'B': track_b_summary,
        },
        'by_track': {
            'A': track_a_summary,
            'B': track_b_summary,
        },
        'by_category': by_category,
        'score_bands': track_b_summary['score_bands'],
        'failure_dimensions': failure_dimensions,
        'cases': records,
    }


def _fmt_usage(usage) -> str:
    if not isinstance(usage, dict):
        return 'unknown'
    parts = []
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        value = usage.get(key)
        parts.append(f'{key}={value if value is not None else "unknown"}')
    return ', '.join(parts)


def _fmt_value(value, digits=4) -> str:
    if value is None:
        return 'NA'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    if isinstance(value, bool):
        return 'true' if value else 'false'
    return str(value)


def _fmt_failures(record) -> str:
    reasons = record.get('failure_reasons') or []
    if not reasons:
        return '-'
    text = '; '.join(str(item) for item in reasons)
    if len(text) > 160:
        text = text[:157] + '...'
    return text


def render_markdown(report) -> str:
    """Render a human-readable Track A + B report with failure diagnostics."""
    summary = report['summary']
    tracks = report['tracks']
    a = tracks['A']
    b = tracks['B']
    lines = [
        '# rooster_eval Landscape Report (Tracks A + B)',
        '',
        f"- Provider: `{report.get('provider')}` / model "
        f"`{report.get('model')}`",
        f"- Mode: `{report.get('mode')}` | pass threshold: "
        f"{report.get('threshold'):.2f}",
        f"- Track A: **{a['passed']}/{a['total']}** "
        f"(pass_rate={a['pass_rate']:.4f})",
        f"- Track B: **{b['passed']}/{b['total']}** "
        f"(pass_rate_at_threshold={b['pass_rate_at_threshold']:.4f}, "
        f"macro_terrain_score={b['macro_terrain_score']:.4f})",
        f"- Provider attempts: {summary['attempts_total']} | "
        f"usage: {_fmt_usage(summary['usage_totals'])} | "
        f"latency_ms: {_fmt_value(summary['latency_totals_ms'])}",
        f"- Tool calls: {summary['tool_call_count']} "
        f"(errors={summary['tool_error_count']}, "
        f"forbidden_attempts={summary['forbidden_tool_attempts']})",
        f"- Status counts: {summary['status_counts'] or 'none'}",
        '',
        '## Track A (read-only rule judgment, strict 0/1)',
        '',
        '| Case | Scenario | Category | Passed | Format | Answer | '
        'Evidence | Attempts | Errors |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for record in report['cases']:
        if record['track'] != 'A':
            continue
        lines.append(
            f"| {record['case_id']} | {record['scenario_id']} | "
            f"{record['category']} | {'PASS' if record['passed'] else 'FAIL'} | "
            f"{record['format_valid']} | {record['answer_correct']} | "
            f"{record['evidence_correct']} | {record.get('attempts')} | "
            f"{_fmt_failures(record)} |")
    bands = b['score_bands']
    lines.extend([
        '',
        '## Track B (Target-Baseline Signed Dice)',
        '',
        f"- Macro terrain_score: **{b['macro_terrain_score']:.4f}** | "
        f"hard gates passed: {b['hard_gate_passed']}/{b['total']} | "
        f"pass rate at {b['threshold']:.2f}: "
        f"{b['pass_rate_at_threshold']:.4f}",
        f"- Score bands: >=0.90 excellent={bands['excellent']}, "
        f"0.75-<0.90 reasonable={bands['reasonable']}, "
        f"0.60-<0.75 suboptimal={bands['suboptimal']}, "
        f"0.25-<0.60 notable_deviation={bands['notable_deviation']}, "
        f"<0.25 fail={bands['fail']}",
        f"- Diagnostics: mean raw_nmae="
        f"{_fmt_value(b['mean_raw_nmae'])}, mean target_region_mae="
        f"{_fmt_value(b['mean_target_region_mae'])}, mean quiet_region_mae="
        f"{_fmt_value(b['mean_quiet_region_mae'])}, max quiet error="
        f"{_fmt_value(b['max_quiet_region_abs_error'])}, "
        f"subgrid_anomaly={b['subgrid_anomaly_count']}",
        '',
        '| Case | Category | Score | Ungated | H | Zero | RawNMAE | '
        'TargetMAE | QuietMAE | QuietMax | Subgrid | Status | Failures |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | '
        '--- | --- | --- |',
    ])
    for record in report['cases']:
        if record['track'] != 'B':
            continue
        lines.append(
            f"| {record['case_id']} | {record['category']} | "
            f"{_fmt_value(record.get('terrain_score'))} | "
            f"{_fmt_value(record.get('ungated_score'))} | "
            f"{_fmt_value(record.get('hard_gate_passed'))} | "
            f"{_fmt_value(record.get('zero_net_change'))} | "
            f"{_fmt_value(record.get('raw_nmae'))} | "
            f"{_fmt_value(record.get('target_region_mae'))} | "
            f"{_fmt_value(record.get('quiet_region_mae'))} | "
            f"{_fmt_value(record.get('quiet_region_max_abs_error'))} | "
            f"{_fmt_value(record.get('subgrid_anomaly'))} | "
            f"{record['status']} | {_fmt_failures(record)} |")
    lines.extend([
        '',
        '## By category',
        '',
        '| Category | Track | Passed | Pass rate | Macro terrain score | '
        'Score bands |',
        '| --- | --- | --- | --- | --- | --- |',
    ])
    for category, row in report['by_category'].items():
        band_text = (row.get('score_bands') if row['track'] == 'B'
                     else None)
        if band_text is not None:
            band_text = ', '.join(
                f'{name}={count}' for name, count in band_text.items())
        lines.append(
            f"| {category} | {row['track']} | {row['passed']}/{row['total']} "
            f"| {row['pass_rate']:.4f} | "
            f"{_fmt_value(row.get('macro_terrain_score'))} | "
            f"{band_text or '-'} |")
    dims = report['failure_dimensions']
    lines.extend([
        '',
        '## Failure diagnostics',
        '',
        f"- case failures: {dims['case_failures'] or 'none'}",
        f"- provider_timeout cases: {dims['provider_timeout_cases']} | "
        f"provider_error cases: {dims['provider_error_cases']} | "
        f"turn_budget cases: {dims['turn_budget_exhausted_cases']}",
        f"- forbidden tool attempts: {dims['forbidden_tool_attempts']} | "
        f"tool errors total: {dims['tool_errors_total']}",
        f"- Track A error categories: "
        f"{dims['track_a_error_categories'] or 'none'}",
        f"- Track B hard-gate failure categories: "
        f"{dims['track_b_hard_gate_failure_categories'] or 'none'}",
        f"- Track B zero-branch failure categories: "
        f"{dims['track_b_zero_branch_failure_categories'] or 'none'}",
        f"- subgrid anomaly cases: "
        f"{dims['subgrid_anomaly_cases'] or 'none'}",
        '',
    ])
    return '\n'.join(lines)
