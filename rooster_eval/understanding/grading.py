"""Strict JSON validation, answer comparison and evidence grading."""
from collections import Counter
from datetime import datetime
import json
import math
from zoneinfo import ZoneInfo


def strict_json_loads(content):
    """Parse JSON rejecting duplicate object keys and NaN/Infinity constants."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError('content must be a non-empty JSON string')

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON key: ' + str(key))
            result[key] = value
        return result

    def reject_constant(token):
        raise ValueError('invalid JSON number: ' + str(token))

    return json.loads(content, object_pairs_hook=unique_object,
                      parse_constant=reject_constant)


def _type_matches(value, kind):
    if kind == 'object':
        return type(value) is dict
    if kind == 'array':
        return type(value) is list
    if kind == 'string':
        return type(value) is str
    if kind == 'integer':
        return type(value) is int
    if kind == 'number':
        return (type(value) in (int, float)
                and math.isfinite(float(value)))
    if kind == 'boolean':
        return type(value) is bool
    if kind == 'null':
        return value is None
    return False


def validate_schema(value, schema, path='$'):
    """Validate a value against the strict answer subset of JSON Schema."""
    errors = []
    kind = schema.get('type')
    kinds = kind if isinstance(kind, list) else [kind]
    if kind is not None and not any(_type_matches(value, k) for k in kinds):
        expected = ' or '.join(str(k) for k in kinds)
        return [f'{path}: expected {expected}']
    if 'const' in schema and value != schema['const']:
        errors.append(f'{path}: wrong constant')
    if 'enum' in schema and value not in schema['enum']:
        errors.append(f'{path}: invalid option')
    if isinstance(value, dict):
        properties = schema.get('properties') or {}
        for key in schema.get('required', ()):
            if key not in value:
                errors.append(f'{path}.{key}: missing')
        if schema.get('additionalProperties') is False:
            errors.extend(f'{path}.{key}: unexpected'
                          for key in sorted(value.keys() - properties.keys()))
        for key in sorted(value.keys() & properties.keys()):
            errors.extend(validate_schema(value[key], properties[key],
                                          f'{path}.{key}'))
    if isinstance(value, list):
        if 'minItems' in schema and len(value) < schema['minItems']:
            errors.append(f'{path}: too few items')
        if 'maxItems' in schema and len(value) > schema['maxItems']:
            errors.append(f'{path}: too many items')
        if schema.get('uniqueItems'):
            canonical = [json.dumps(item, sort_keys=True, separators=(',', ':'))
                         for item in value]
            if len(set(canonical)) != len(canonical):
                errors.append(f'{path}: duplicate items')
        if 'items' in schema:
            for index, item in enumerate(value):
                errors.extend(validate_schema(item, schema['items'],
                                              f'{path}[{index}]'))
    return errors


def _parse_instant(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('timestamp must be a non-empty string')
    parsed = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('timestamp requires an explicit offset')
    return parsed


def compare_answer(actual, expected, *, tolerance=0.0, tolerance_fields=(),
                   unordered_fields=(), path=(), zone_name=None):
    """Compare a submitted answer with the deterministic gold answer.

    All values match exactly (including integer/bool types) except:
    - dotted field paths listed in ``tolerance_fields`` allow a narrow
      absolute float tolerance (T7 physiology metrics only);
    - fields listed in ``unordered_fields`` compare as multisets (event ID
      lists);
    - keys ending in ``_local`` compare both the absolute instant and the
      numeric UTC offset expected in the answer's IANA timezone.
    """
    dotted = '.'.join(str(part) for part in path)
    if dotted in tolerance_fields:
        if type(actual) is bool or type(actual) not in (int, float):
            return False
        if not math.isfinite(float(actual)):
            return False
        return abs(float(actual) - float(expected)) <= float(tolerance) + 1e-9
    if type(expected) is bool:
        return type(actual) is bool and actual == expected
    if type(expected) is int:
        return type(actual) is int and actual == expected
    if type(expected) is float:
        return (type(actual) in (int, float) and type(actual) is not bool
                and math.isfinite(float(actual))
                and float(actual) == float(expected))
    if expected is None:
        return actual is None
    if isinstance(expected, str):
        key = path[-1] if path else None
        if isinstance(key, str) and key.endswith('_local'):
            try:
                supplied = _parse_instant(actual)
                gold = _parse_instant(expected)
                zone = ZoneInfo(zone_name or 'UTC')
                return (supplied == gold
                        and supplied.utcoffset()
                        == gold.astimezone(zone).utcoffset())
            except (ValueError, TypeError):
                return False
        return type(actual) is str and actual == expected
    if isinstance(expected, list):
        if type(actual) is not list:
            return False
        key = path[-1] if path else None
        if key in unordered_fields:
            try:
                return (Counter(json.dumps(item, sort_keys=True,
                                           separators=(',', ':'))
                                for item in actual)
                        == Counter(json.dumps(item, sort_keys=True,
                                              separators=(',', ':'))
                                   for item in expected))
            except (TypeError, ValueError):
                return False
        if len(actual) != len(expected):
            return False
        return all(compare_answer(supplied, gold, tolerance=tolerance,
                                  tolerance_fields=tolerance_fields,
                                  unordered_fields=unordered_fields,
                                  path=path + (index,), zone_name=zone_name)
                   for index, (supplied, gold) in enumerate(zip(actual, expected)))
    if isinstance(expected, dict):
        if type(actual) is not dict or actual.keys() != expected.keys():
            return False
        local_zone = (expected.get('timezone')
                      if isinstance(expected.get('timezone'), str)
                      else zone_name)
        return all(compare_answer(actual[key], expected[key],
                                  tolerance=tolerance,
                                  tolerance_fields=tolerance_fields,
                                  unordered_fields=unordered_fields,
                                  path=path + (key,), zone_name=local_zone)
                   for key in expected)
    return type(actual) is type(expected) and actual == expected


_EVENT_LIST_KEYS = ('actual_sleep', 'duty', 'commute', 'flexible_commitments',
                    'fixed_commitments', 'other_events')


def extract_observed_event_ids(payload):
    """All Timeline event IDs actually present in a successful observe result."""
    ids = set()
    if not isinstance(payload, dict):
        return ids
    schedule = payload.get('schedule') or {}
    if not isinstance(schedule, dict):
        return ids
    for key in _EVENT_LIST_KEYS:
        for event in schedule.get(key) or []:
            if isinstance(event, dict) and isinstance(event.get('id'), str):
                ids.add(event['id'])
    return ids


def trace_observation(tool_trace):
    """Successful observe call presence and the union of observed event IDs."""
    succeeded = False
    seen = set()
    for call in tool_trace or []:
        if call.get('name') != 'observe':
            continue
        result = call.get('result')
        if (call.get('allowed') is True and call.get('executed') is True
                and call.get('ok') is True and isinstance(result, dict)
                and result.get('ok') is True):
            succeeded = True
            seen.update(extract_observed_event_ids(result))
    return seen, succeeded


def _blank_result(question):
    return {
        'scenario_id': question.scenario_id,
        'question_id': question.question_id,
        'question_type': question.question_type,
        'format_valid': False,
        'answer_correct': False,
        'evidence_correct': False,
        'passed': False,
        'score': 0,
        'errors': [],
        'submitted_answer': None,
        'submitted_evidence_event_ids': None,
    }


def grade_scenario(questions, content, tool_trace, failure_kind=None):
    """Grade one scenario batch; always returns one result per question."""
    questions = list(questions)
    outputs = {question.question_id: _blank_result(question)
               for question in questions}
    if failure_kind is not None:
        for question in questions:
            outputs[question.question_id]['errors'] = [str(failure_kind)]
        return [outputs[question.question_id] for question in questions]

    def fail_all(errors):
        for question in questions:
            result = outputs[question.question_id]
            result['errors'] = list(errors)
        return [outputs[question.question_id] for question in questions]

    try:
        parsed = strict_json_loads(content)
    except (ValueError, TypeError) as exc:
        return fail_all(['invalid_json: ' + str(exc)])
    if (type(parsed) is not dict or set(parsed.keys()) != {'answers'}
            or type(parsed.get('answers')) is not list):
        return fail_all(['batch_schema: expected {"answers": [...]}'])
    expected_ids = [question.question_id for question in questions]
    by_id = {}
    batch_errors = []
    for index, entry in enumerate(parsed['answers']):
        if type(entry) is not dict:
            batch_errors.append(f'answers[{index}]: expected object')
            continue
        question_id = entry.get('question_id')
        if type(question_id) is not str:
            batch_errors.append(f'answers[{index}].question_id: expected string')
            continue
        if question_id not in expected_ids:
            batch_errors.append(f'unexpected_question_id: {question_id}')
            continue
        by_id.setdefault(question_id, []).append(entry)
    if batch_errors:
        return fail_all(batch_errors)

    observed_ids, observe_succeeded = trace_observation(tool_trace)
    allowed_keys = {'question_id', 'answer', 'evidence_event_ids'}
    for question in questions:
        result = outputs[question.question_id]
        entries = by_id.get(question.question_id, [])
        if not entries:
            result['errors'] = ['missing_question']
            continue
        if len(entries) > 1:
            result['errors'] = [
                'duplicate_question_id: ' + question.question_id]
            continue
        entry = entries[0]
        keys = set(entry.keys())
        if keys != allowed_keys:
            errors = [f'$.{key}: unexpected' for key in sorted(keys - allowed_keys)]
            errors.extend(f'$.{key}: missing'
                          for key in sorted(allowed_keys - keys))
            result['errors'] = errors
            continue
        answer = entry.get('answer')
        evidence = entry.get('evidence_event_ids')
        errors = validate_schema(answer, question.answer_schema, path='$.answer')
        errors.extend(validate_schema(
            evidence, {'type': 'array', 'items': {'type': 'string'}},
            path='$.evidence_event_ids'))
        if errors:
            result['errors'] = errors
            continue
        result['format_valid'] = True
        result['submitted_answer'] = answer
        result['submitted_evidence_event_ids'] = list(evidence)
        result['answer_correct'] = compare_answer(
            answer, question.expected_answer,
            tolerance=question.tolerance,
            tolerance_fields=question.tolerance_fields,
            unordered_fields=question.unordered_fields)
        submitted = set(evidence)
        expected = set(question.expected_evidence)
        result['evidence_correct'] = bool(
            observe_succeeded and submitted == expected
            and submitted <= observed_ids)
        if not result['answer_correct']:
            result['errors'].append('answer_mismatch')
        if not result['evidence_correct']:
            result['errors'].append('evidence_mismatch_or_missing_observe')
        result['passed'] = bool(result['format_valid']
                                and result['answer_correct']
                                and result['evidence_correct'])
        result['score'] = int(result['passed'])
    return [outputs[question.question_id] for question in questions]
