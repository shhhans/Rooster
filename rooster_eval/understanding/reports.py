"""Structured JSON and Markdown reports for understanding v2 runs."""
from collections import Counter

from rooster_eval.ablation.runner import _totals

REPORT_SCHEMA_VERSION = 'rooster-eval-understanding-v2-report'
QUESTION_TYPES = ('T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7')
FAILURE_KINDS = ('provider_timeout', 'provider_error', 'turn_budget_exhausted')


def _error_category(error):
    text = str(error)
    if text.startswith('invalid_json'):
        return 'invalid_json'
    if text.startswith('missing_question'):
        return 'missing_question'
    if text.startswith('duplicate_question_id'):
        return 'duplicate_question_id'
    if (text.startswith('batch_schema')
            or text.startswith('unexpected_question_id')
            or text.startswith('answers[')):
        return 'batch_schema'
    if text in ('answer_mismatch', 'evidence_mismatch_or_missing_observe',
                'provider_timeout', 'provider_error',
                'turn_budget_exhausted'):
        return text
    if text.startswith('$'):
        return 'answer_schema_invalid'
    return 'other_error'


def _question_error_categories(question):
    categories = []
    for error in question.get('errors') or []:
        category = _error_category(error)
        if category not in categories:
            categories.append(category)
    return categories


def build_report(suite, records, provider, config) -> dict:
    """Aggregate scenario records into per-question/scenario/type diagnostics."""
    questions = [question for record in records
                 for question in record['questions']]
    total = len(questions)
    passed = sum(1 for question in questions if question['passed'])
    format_valid = sum(1 for question in questions if question['format_valid'])
    answer_correct = sum(1 for question in questions if question['answer_correct'])
    evidence_correct = sum(1 for question in questions
                           if question['evidence_correct'])
    all_rounds = [round_record for record in records
                  for round_record in record['rounds']]
    usage_totals, latency_totals_ms = _totals(all_rounds)
    attempts_total = sum(int(record.get('attempts') or 0) for record in records)
    tool_calls = [call for record in records for call in record['tool_calls']]
    tool_errors = sum(1 for call in tool_calls if not call.get('ok'))
    forbidden_attempts = sum(int(record.get('forbidden_tool_attempts') or 0)
                             for record in records)
    scenario_failures = Counter(
        record['failure_kind'] for record in records
        if record.get('failure_kind'))
    error_categories = Counter()
    for question in questions:
        for category in _question_error_categories(question):
            error_categories[category] += 1

    by_scenario = {}
    for record in records:
        scenario_questions = record['questions']
        scenario_tool_calls = record['tool_calls']
        by_scenario[record['scenario_id']] = {
            'scenario_id': record['scenario_id'],
            'frozen_moment': record.get('frozen_moment'),
            'reference_time_utc': record.get('reference_time_utc'),
            'total': len(scenario_questions),
            'passed': sum(1 for q in scenario_questions if q['passed']),
            'score': sum(int(q['score']) for q in scenario_questions),
            'format_valid': sum(1 for q in scenario_questions
                                if q['format_valid']),
            'answer_correct': sum(1 for q in scenario_questions
                                  if q['answer_correct']),
            'evidence_correct': sum(1 for q in scenario_questions
                                    if q['evidence_correct']),
            'status': record['status'],
            'failure_kind': record.get('failure_kind'),
            'attempts': record.get('attempts'),
            'usage': record.get('usage'),
            'latency_ms': record.get('latency_ms'),
            'round_count': len(record['rounds']),
            'tool_call_count': len(scenario_tool_calls),
            'tool_error_count': sum(1 for call in scenario_tool_calls
                                    if not call.get('ok')),
            'forbidden_tool_attempts': record.get(
                'forbidden_tool_attempts', 0),
            'observe_succeeded': record.get('observe_succeeded'),
            'state_unchanged': record.get('state_unchanged'),
        }

    by_type = {}
    for question_type in QUESTION_TYPES:
        typed = [question for question in questions
                 if question['question_type'] == question_type]
        by_type[question_type] = {
            'question_type': question_type,
            'total': len(typed),
            'passed': sum(1 for q in typed if q['passed']),
            'score': sum(int(q['score']) for q in typed),
            'format_valid': sum(1 for q in typed if q['format_valid']),
            'answer_correct': sum(1 for q in typed if q['answer_correct']),
            'evidence_correct': sum(1 for q in typed if q['evidence_correct']),
            'failed_format': sum(1 for q in typed if not q['format_valid']),
            'failed_answer': sum(1 for q in typed if not q['answer_correct']),
            'failed_evidence': sum(1 for q in typed if not q['evidence_correct']),
            'error_categories': dict(Counter(
                category for question in typed
                for category in _question_error_categories(question))),
        }

    failure_dimensions = {
        'format_valid_failures': sum(1 for q in questions
                                     if not q['format_valid']),
        'answer_correct_failures': sum(1 for q in questions
                                       if not q['answer_correct']),
        'evidence_correct_failures': sum(1 for q in questions
                                         if not q['evidence_correct']),
        'scenario_failure_count': sum(scenario_failures.values()),
        'scenario_failures': dict(scenario_failures),
        'provider_timeout_questions': error_categories.get('provider_timeout', 0),
        'provider_error_questions': error_categories.get('provider_error', 0),
        'turn_budget_exhausted_questions': error_categories.get(
            'turn_budget_exhausted', 0),
        'forbidden_tool_attempts': forbidden_attempts,
        'tool_errors_total': tool_errors,
        'error_categories': dict(error_categories),
    }

    summary = {
        'total_questions': total,
        'passed': passed,
        'failed': total - passed,
        'score': passed,
        'max_score': total,
        'pass_rate': (passed / total) if total else 0.0,
        'format_valid': format_valid,
        'answer_correct': answer_correct,
        'evidence_correct': evidence_correct,
        'scenario_count': len(records),
        'passing_scenarios': sum(1 for record in records
                                 if record['status'] == 'passed'),
        'scenario_failures': dict(scenario_failures),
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
        'summary': summary,
        'by_scenario': by_scenario,
        'by_type': by_type,
        'failure_dimensions': failure_dimensions,
        'questions': questions,
    }


def _fmt_usage(usage) -> str:
    if not isinstance(usage, dict):
        return 'unknown'
    parts = []
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        value = usage.get(key)
        parts.append(f'{key}={value if value is not None else "unknown"}')
    return ', '.join(parts)


def _fmt_value(value) -> str:
    if value is None:
        return 'unknown'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_markdown(report) -> str:
    """Render a human-readable report with scenario/type/failure breakdowns."""
    summary = report['summary']
    lines = [
        '# rooster_eval Understanding v2 Report (Eva A–F × T1–T7)',
        '',
        f"- Provider: `{report.get('provider')}` / model `{report.get('model')}`",
        f"- Mode: `{report.get('mode')}`",
        f"- Score: **{summary['passed']}/{summary['total_questions']}** "
        f"(score={summary['score']}, pass_rate={summary['pass_rate']:.4f})",
        f"- Dimensions: format_valid={summary['format_valid']}/"
        f"{summary['total_questions']}, answer_correct="
        f"{summary['answer_correct']}/{summary['total_questions']}, "
        f"evidence_correct={summary['evidence_correct']}/"
        f"{summary['total_questions']}",
        f"- Provider attempts: {summary['attempts_total']} | "
        f"usage: {_fmt_usage(summary['usage_totals'])} | "
        f"latency_ms: {_fmt_value(summary['latency_totals_ms'])}",
        f"- Tool calls: {summary['tool_call_count']} "
        f"(errors={summary['tool_error_count']}, "
        f"forbidden_attempts={summary['forbidden_tool_attempts']})",
        f"- Scenario failures: {summary['scenario_failures'] or 'none'}",
        '',
        '## By scenario',
        '',
        '| Scenario | Moment | Reference Time | Passed | Format | Answer | '
        'Evidence | Status | Attempts | Usage |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for scenario_id, row in report['by_scenario'].items():
        lines.append(
            f"| {scenario_id} | {row.get('frozen_moment')} | "
            f"{row.get('reference_time_utc')} | {row['passed']}/{row['total']} | "
            f"{row['format_valid']}/{row['total']} | "
            f"{row['answer_correct']}/{row['total']} | "
            f"{row['evidence_correct']}/{row['total']} | {row['status']} | "
            f"{row.get('attempts')} | {_fmt_usage(row.get('usage'))} |")
    lines.extend([
        '',
        '## By question type',
        '',
        '| Type | Passed | Format valid | Answer correct | Evidence correct | '
        'Failed format | Failed answer | Failed evidence | Error categories |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ])
    for question_type in QUESTION_TYPES:
        row = report['by_type'].get(question_type)
        if not row:
            continue
        categories = ', '.join(f'{key}={value}'
                               for key, value in sorted(
                                   row.get('error_categories', {}).items()))
        lines.append(
            f"| {question_type} | {row['passed']}/{row['total']} | "
            f"{row['format_valid']}/{row['total']} | "
            f"{row['answer_correct']}/{row['total']} | "
            f"{row['evidence_correct']}/{row['total']} | "
            f"{row['failed_format']} | {row['failed_answer']} | "
            f"{row['failed_evidence']} | {categories or '-'} |")
    dimensions = report['failure_dimensions']
    lines.extend([
        '',
        '## Failure breakdown',
        '',
        f"- format_valid failures: {dimensions['format_valid_failures']}",
        f"- answer_correct failures: {dimensions['answer_correct_failures']}",
        f"- evidence_correct failures: "
        f"{dimensions['evidence_correct_failures']}",
        f"- scenario failures: {dimensions['scenario_failures'] or 'none'}",
        f"- provider_timeout questions: "
        f"{dimensions['provider_timeout_questions']}",
        f"- provider_error questions: "
        f"{dimensions['provider_error_questions']}",
        f"- turn_budget_exhausted questions: "
        f"{dimensions['turn_budget_exhausted_questions']}",
        f"- forbidden tool attempts: {dimensions['forbidden_tool_attempts']}",
        f"- tool errors total: {dimensions['tool_errors_total']}",
        f"- error categories: "
        f"{dict(sorted(dimensions.get('error_categories', {}).items())) or 'none'}",
        '',
        '## Per-question results',
        '',
        '| Scenario | Q | Passed | Format | Answer | Evidence | Errors |',
        '| --- | --- | --- | --- | --- | --- | --- |',
    ])
    for question in report['questions']:
        errors = '; '.join(question.get('errors') or [])
        if len(errors) > 140:
            errors = errors[:137] + '...'
        lines.append(
            f"| {question['scenario_id']} | {question['question_id']} | "
            f"{'PASS' if question['passed'] else 'FAIL'} | "
            f"{question['format_valid']} | {question['answer_correct']} | "
            f"{question['evidence_correct']} | {errors or '-'} |")
    lines.append('')
    return '\n'.join(lines)
