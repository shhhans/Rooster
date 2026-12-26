"""Strict Track A JSON validation and 0/1 grading."""
from rooster_eval.understanding.grading import (compare_answer,
                                                 strict_json_loads,
                                                 validate_schema)


def _blank(case):
    return {
        'case_id': case.case_id,
        'question_type': case.question_type,
        'format_valid': False,
        'answer_correct': False,
        'evidence_correct': False,
        'passed': False,
        'score': 0,
        'errors': [],
        'submitted_answer': None,
        'submitted_evidence_event_ids': None,
    }


def grade_track_a_case(case, content, tool_trace, *, observed_ids,
                       observe_succeeded, inspect_succeeded,
                       failure_kind=None, forbidden_attempts=0,
                       state_unchanged=True):
    """Grade one Track A case with strict 0/1 scoring.

    Passing requires strict JSON output, exact answer match, exact evidence
    IDs that appeared in a successful observe payload, a successful required
    inspect_landscape call, no forbidden tool attempt, and unchanged state.
    """
    result = _blank(case)
    if failure_kind is not None:
        result['errors'] = [str(failure_kind)]
        return result
    try:
        parsed = strict_json_loads(content)
    except (ValueError, TypeError) as exc:
        result['errors'] = ['invalid_json: ' + str(exc)]
        return result
    if type(parsed) is not dict or set(parsed.keys()) != {
            'answer', 'evidence_event_ids'}:
        result['errors'] = [
            'answer_schema: expected {"answer":{...},"evidence_event_ids":[...]}']
        return result
    answer = parsed.get('answer')
    evidence = parsed.get('evidence_event_ids')
    errors = validate_schema(answer, case.answer_schema, path='$.answer')
    errors.extend(validate_schema(
        evidence, {'type': 'array', 'items': {'type': 'string'}},
        path='$.evidence_event_ids'))
    if errors:
        result['errors'] = errors
        return result
    result['format_valid'] = True
    result['submitted_answer'] = answer
    result['submitted_evidence_event_ids'] = list(evidence)
    result['answer_correct'] = compare_answer(
        answer, case.expected_answer,
        unordered_fields=case.unordered_fields)
    submitted = set(evidence)
    expected = set(case.expected_evidence)
    found_observed = set(observed_ids or ())
    evidence_ok = bool(observe_succeeded and submitted == expected
                       and submitted <= found_observed)
    if case.require_inspect_landscape and not inspect_succeeded:
        evidence_ok = False
        result['errors'].append('missing_inspect_landscape')
    result['evidence_correct'] = evidence_ok
    if not result['answer_correct']:
        result['errors'].append('answer_mismatch')
    if not result['evidence_correct']:
        result['errors'].append('evidence_mismatch_or_missing_observe')
    if forbidden_attempts:
        result['errors'].append('forbidden_tool_attempt')
    if not state_unchanged:
        result['errors'].append('state_changed')
    result['passed'] = bool(
        result['format_valid'] and result['answer_correct']
        and result['evidence_correct'] and forbidden_attempts == 0
        and state_unchanged)
    result['score'] = int(result['passed'])
    return result
