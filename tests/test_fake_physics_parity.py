"""Parity lock between ``fake_physics`` and the real Layer 2 Strict Validity Gate.

Issue #36 requires the ablation mechanism tests to run on deterministic
doubles WITHOUT weakening the judgments they rely on. This lock pins the
fake ``evaluate_sleep_plan`` against the REAL evaluator on the three sample
classes the mock provider builds for every scenario:

1. the gate-valid habitual plan (mock sample 0),
2. a duty-overlap gate-failure plan (a mock-provider habitual block extended
   30 minutes into the duty span that starts exactly at its wake), and
3. the alternate valid plan (mock sample 2, "another normal sample").

For every class the fake must agree with the real gate on ``passed``, the
record-level ``failure_kind`` derivation (``None`` vs ``'gate_failure'``)
and the sorted ``failure_reasons`` code set. The fake models exactly the
geometric hard-constraint codes (``duty_overlap`` /
``fixed_commitment_overlap`` / ``nap_inertia_buffer_violation``); the duty-
overlap class is constructed so the REAL gate also reports exactly that one
code (its onset stays identical, so all physiological criteria still pass),
which is asserted as a loud precondition before the parity comparison.

The physiological codes the fake deliberately does not emulate (SOL hard
gate, Eq 17/18, sleep efficiency) surface on the mock provider's raw
fragment variant; that variant's real evaluation is asserted here to
document the boundary honestly (fake and real agree on ``passed`` and on
``duty_overlap`` attribution; the extra physiological codes are exactly the
declared out-of-scope set).
"""
import pytest

from rooster_eval.ablation.fixtures import load_scenario
from rooster_eval.ablation.provider import mock_blocks
from app.evaluation import evaluate_sleep_plan as real_evaluate_sleep_plan

from tests.helpers.fake_physics import (FAKE_GATE_CODES, fake_evaluate_sleep_plan,
                                        fake_simulate_instinctive_schedule)

SCENARIO_A = 'eva-a-lhr-outbound-20261112T1300Z'

PHYSIOLOGICAL_CODES = frozenset({'sol_above_hard_gate', 'sol_eq18_min_duration',
                                 'eq17_planned_exceeds_spontaneous',
                                 'sleep_efficiency_below_85'})


def _record_failure(report):
    """The record-level verdict the harness derives from one report."""
    if report.validity_gate.passed:
        return True, None, []
    return False, 'gate_failure', sorted({reason.code
                                          for reason in report.validity_gate.failure_reasons})


def _duty_overlap_sample(scenario):
    """Mock-provider valid plan with one block extended into its duty span.

    ``mock_valid_blocks`` clips the habitual nights to the free spans; block
    ``mock-1`` ends exactly at the second duty span's start, so extending its
    end by 30 minutes creates a pure geometric ``duty_overlap`` failure while
    the sleep onset (and therefore every physiological criterion) is
    unchanged.
    """
    from datetime import timedelta
    from app.contracts.time import dt, stamp
    duty_starts = sorted(dt(duty['start_utc']) for duty in scenario.duties)
    blocks = [dict(block) for block in mock_blocks(scenario, 'vanilla_llm', 0, 0)]
    extended = False
    for block in blocks:
        end = dt(block['end_utc'])
        if any(end <= duty_start <= end + timedelta(minutes=30) for duty_start in duty_starts):
            block['end_utc'] = stamp(end + timedelta(minutes=30))
            extended = True
            break
    assert extended, 'fixture no longer exposes a block ending at a duty start'
    return blocks


def test_parity_lock_on_mock_provider_sample_classes():
    scenario = load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json')
    snapshot = scenario.planner_snapshot()
    horizon = scenario.horizon_hours

    valid = mock_blocks(scenario, 'vanilla_llm', 0, 0)
    duty_overlap = _duty_overlap_sample(scenario)
    alternate = mock_blocks(scenario, 'vanilla_llm', 2, 0)
    cases = [('valid (mock sample 0)', valid),
             ('duty_overlap failure', duty_overlap),
             ('alternate valid (mock sample 2)', alternate)]

    for name, blocks in cases:
        real = real_evaluate_sleep_plan(snapshot, blocks, reference_time_utc=scenario.reference_time_utc,
                                        horizon_hours=horizon)
        fake = fake_evaluate_sleep_plan(snapshot, blocks, reference_time_utc=scenario.reference_time_utc,
                                        horizon_hours=horizon)
        real_verdict = _record_failure(real)
        fake_verdict = _record_failure(fake)
        assert fake_verdict == real_verdict, (
            f'{name}: fake gate verdict {fake_verdict} != real gate verdict {real_verdict}')
    # Loud precondition: the constructed duty-overlap class must fail the REAL
    # gate through exactly the geometric code the fake models -- if the fixture
    # or the gate drifts, this fails before any silent parity weakening.
    real = real_evaluate_sleep_plan(snapshot, duty_overlap,
                                    reference_time_utc=scenario.reference_time_utc,
                                    horizon_hours=horizon)
    real_codes = sorted({reason.code for reason in real.validity_gate.failure_reasons})
    assert real_codes == ['duty_overlap'], (
        f'duty-overlap parity sample drifted: real gate now reports {real_codes}')

    # Declared modeling boundary: on the mock provider's raw fragment variant
    # the real gate adds physiological codes the fake does not emulate; the
    # verdict (passed / failure_kind) and the duty_overlap attribution must
    # still agree, and the delta must be exactly the declared code set.
    fragment = mock_blocks(scenario, 'vanilla_llm', 1, 0)
    real = real_evaluate_sleep_plan(snapshot, fragment, reference_time_utc=scenario.reference_time_utc,
                                    horizon_hours=horizon)
    fake = fake_evaluate_sleep_plan(snapshot, fragment, reference_time_utc=scenario.reference_time_utc,
                                    horizon_hours=horizon)
    real_codes = {reason.code for reason in real.validity_gate.failure_reasons}
    fake_codes = {reason.code for reason in fake.validity_gate.failure_reasons}
    assert real.validity_gate.passed is False and fake.validity_gate.passed is False
    assert 'duty_overlap' in real_codes and 'duty_overlap' in fake_codes
    assert real_codes - fake_codes <= PHYSIOLOGICAL_CODES
    assert fake_codes <= set(FAKE_GATE_CODES)


def test_parity_lock_on_instinctive_fallback_plan():
    """The fallback plan (the evaluation denominator) agrees on all three axes."""
    from app.evaluation import simulate_instinctive_schedule
    scenario = load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json')
    snapshot = scenario.planner_snapshot()
    fallback = simulate_instinctive_schedule(snapshot, reference_time_utc=scenario.reference_time_utc,
                                             horizon_hours=scenario.horizon_hours)
    blocks = list(fallback.sleep_blocks)
    real = real_evaluate_sleep_plan(snapshot, blocks, reference_time_utc=scenario.reference_time_utc,
                                    horizon_hours=scenario.horizon_hours)
    fake = fake_evaluate_sleep_plan(snapshot, blocks, reference_time_utc=scenario.reference_time_utc,
                                    horizon_hours=scenario.horizon_hours)
    assert _record_failure(fake) == _record_failure(real)
    assert real.validity_gate.passed is True          # the fallback must stay feasible

@pytest.mark.parametrize('realized', [False, True])
def test_fake_report_structure_is_consumer_complete(realized):
    """Every consumer-accessed report field exists and serializes (both views)."""
    scenario = load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json')
    snapshot = scenario.planner_snapshot()
    blocks = mock_blocks(scenario, 'vanilla_llm', 0, 0)
    fake = fake_evaluate_sleep_plan(snapshot, blocks, reference_time_utc=scenario.reference_time_utc,
                                    horizon_hours=scenario.horizon_hours,
                                    realized_sensitivity=realized)
    payload = fake.to_dict()
    for key in ('reference_time_utc', 'horizon_hours', 'horizon_end_utc', 'timeline_identity',
                'validity_gate', 'per_block_diagnostics', 'recovery_curve',
                'circadian_alignment', 'waking_quality', 'kernel', 'api_version',
                'physiology_kernel'):
        assert key in payload, key
    if realized:
        assert 'realized_sensitivity' in payload and payload['realized_sensitivity'] is not None
    else:
        assert payload.get('realized_sensitivity') is None
    # pairwise comparison between two fake reports on the same snapshot works
    from app.evaluation import compare_sleep_plans
    other = fake_evaluate_sleep_plan(snapshot, blocks[:1],
                                     reference_time_utc=scenario.reference_time_utc,
                                     horizon_hours=scenario.horizon_hours)
    comparison = compare_sleep_plans(fake, other)
    assert comparison.delta_w_eff == 0.0 and comparison.common_awake_delta_rt_ms is None


def test_fake_simulate_is_deterministic_and_gate_passing():
    """Fake instinctive plans: 1-2 non-overlapping free-span blocks, stable."""
    scenario = load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json')
    snapshot = scenario.planner_snapshot()
    result_a = fake_simulate_instinctive_schedule(snapshot, reference_time_utc=scenario.reference_time_utc,
                                                  horizon_hours=scenario.horizon_hours)
    result_b = fake_simulate_instinctive_schedule(snapshot, reference_time_utc=scenario.reference_time_utc,
                                                  horizon_hours=scenario.horizon_hours)
    assert result_a.sleep_blocks == result_b.sleep_blocks
    assert result_a.is_feasible and result_a.failure_kind is None
    assert 1 <= len(result_a.sleep_blocks) <= 2
    spans = sorted((block['start_utc'], block['end_utc']) for block in result_a.sleep_blocks)
    assert all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))
    report = fake_evaluate_sleep_plan(snapshot, result_a.sleep_blocks,
                                      reference_time_utc=scenario.reference_time_utc,
                                      horizon_hours=scenario.horizon_hours)
    assert report.validity_gate.passed                # placed blocks never overlap duty
    other_scenario = load_scenario('rooster_eval/scenarios/eva-b-lhr-return-prep-20261114T1200Z.json')
    result_c = fake_simulate_instinctive_schedule(other_scenario.planner_snapshot(),
                                                  reference_time_utc=other_scenario.reference_time_utc,
                                                  horizon_hours=other_scenario.horizon_hours)
    assert result_c.sleep_blocks != result_a.sleep_blocks     # distinct plans per scenario
