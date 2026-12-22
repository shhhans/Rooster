"""Issue #27 resilience tests: streaming traces, resume, fingerprints, concurrency.

Contracts under test:

1. per-sample atomic append to ``traces.jsonl`` (lock + flush + fsync) so a
   crash keeps every completed sample;
2. output-directory protection (refuse clobber, ``--overwrite`` clears,
   ``--resume``/``--overwrite`` mutually exclusive);
3. resume skip policy (skip non-``provider_error``, re-run
   ``provider_error`` appended at the end, ``--skip-provider-errors`` skips
   everything), last-record dedupe and ``resumed`` / ``total_trace_lines``
   metadata;
4. the six-field experiment fingerprint check plus the default
   ``git_commit`` check with ``--allow-commit-mismatch`` escape hatch;
5. bounded ``--concurrency`` with deterministic, serial-identical reports;
6. stderr progress lines and the atomic ``progress.json`` contract;
7. legacy-trace compatibility (no new-field loss, missing fields defaulted);
8. no ``report`` subcommand exists.

Issue #36 (A1): the whole file runs on the deterministic fake physics seam
(``fast_ablation`` from ``tests/conftest.py``) with the fail-fast ODE
solver guard active -- these tests prove engineering mechanisms (fsync,
resume, fingerprints, concurrency, progress contracts), never physics. The
gate semantics they rely on (sample 1 duty-overlap failure, otherwise pass)
are locked against the real gate by ``tests/test_fake_physics_parity.py``.
"""
import argparse
import json
import os
import threading
import time
from pathlib import Path

import pytest

from rooster_eval.ablation import cli as ablation_cli
from rooster_eval.ablation.arms import (ArmRegistry, InstinctiveArm, RoosterFullArm,
                                        VanillaLLMArm)
from rooster_eval.ablation import runner as runner_module
from rooster_eval.ablation.provider import MockLLMProvider, ProviderError, ProviderResponse
from rooster_eval.ablation.runner import (RunConfig, read_trace_lines, run_ablation,
                                          write_outputs)

# Every test in this module runs on the fake-physics seam (mechanism tests:
# zero real ODE calls; the guard fails fast if any test bypasses the doubles).
pytestmark = pytest.mark.usefixtures('fast_ablation')

SCENARIO_A = 'eva-a-lhr-outbound-20261112T1300Z'
SCENARIO_B = 'eva-b-lhr-return-prep-20261114T1200Z'
ARMS = ('instinctive', 'vanilla_llm', 'rooster_full')


def read_records(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def run_cli(out, *extra, samples='1', scenarios=SCENARIO_A):
    """Invoke the ``run`` subcommand serially unless ``extra`` overrides it."""
    return ablation_cli.main(['run', '--mode', 'mock', '--samples', samples,
                              '--scenarios', scenarios, '--output-dir', str(out),
                              '--concurrency', '1', *extra])


def latest_by_unit(lines):
    latest = {}
    for line in lines:
        latest[(line['scenario_id'], line['arm'], line['sample_index'])] = line
    return latest


def flaky_mock_provider(fail_keys):
    """MockLLMProvider subclass raising ProviderError for the given unit keys."""
    class FlakyMock(MockLLMProvider):
        def complete(self, messages, *, key):
            if key in fail_keys:
                raise ProviderError('simulated transient provider outage')
            return super().complete(messages, key=key)
    return FlakyMock


def garbage_mock_provider(bad_keys):
    """MockLLMProvider subclass returning unparseable content for the given keys."""
    class GarbageMock(MockLLMProvider):
        def complete(self, messages, *, key):
            if key in bad_keys:
                return ProviderResponse(content='this is not plan json', finish_reason='stop',
                                        model=self.model, usage=None, latency_ms=None,
                                        raw=None)
            return super().complete(messages, key=key)
    return GarbageMock


def crash_registry(bad_arm='vanilla_llm', crash_from_sample=1):
    """Registry whose LLM arm raises after ``crash_from_sample`` samples."""
    registry = ArmRegistry()
    registry.register('instinctive', InstinctiveArm)

    class Crashy(VanillaLLMArm):
        def plan(self, request, tools):
            if request.sample_index >= crash_from_sample:
                raise RuntimeError('simulated mid-run crash')
            return super().plan(request, tools)

    registry.register('vanilla_llm', Crashy)
    registry.register('rooster_full', RoosterFullArm)
    return registry


# ---------------------------------------------------------------------------
# 1. Sample-level streaming persistence (flush + fsync, crash-safe)
# ---------------------------------------------------------------------------

def test_fsync_called_per_completed_sample(tmp_path, monkeypatch):
    fsync_calls = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, 'fsync', lambda fd: (fsync_calls.append(fd), real_fsync(fd)))
    out = tmp_path / 'out'
    run_cli(out)
    lines = read_records(out / 'traces.jsonl')
    assert len(lines) == 3
    assert len(fsync_calls) >= 3            # one fsync per appended sample line


def test_crash_keeps_completed_samples_in_traces(tmp_path):
    out = tmp_path / 'out'
    config = RunConfig(mode='mock', samples=3, arms=ARMS, scenario_ids=(SCENARIO_A,),
                       registry=crash_registry(), output_dir=str(out), concurrency=1)
    with pytest.raises(RuntimeError, match='simulated mid-run crash'):
        run_ablation(config)
    lines = read_records(out / 'traces.jsonl')
    # serial order: instinctive s0-2 then vanilla s0 completed before the crash
    assert [(line['arm'], line['sample_index']) for line in lines] == [
        ('instinctive', 0), ('instinctive', 1), ('instinctive', 2), ('vanilla_llm', 0)]
    progress = json.loads((out / 'progress.json').read_text(encoding='utf-8'))
    assert progress['completed'] == 4 and progress['total'] == 9


def test_crash_then_resume_completes_the_experiment(tmp_path):
    out = tmp_path / 'out'
    crashed = RunConfig(mode='mock', samples=3, arms=ARMS, scenario_ids=(SCENARIO_A,),
                        registry=crash_registry(), output_dir=str(out), concurrency=1)
    with pytest.raises(RuntimeError):
        run_ablation(crashed)
    resumed = RunConfig(mode='mock', samples=3, arms=ARMS, scenario_ids=(SCENARIO_A,),
                        output_dir=str(out), resume=True, concurrency=1)
    bundle = run_ablation(resumed)
    lines = read_records(out / 'traces.jsonl')
    assert len(lines) == 9
    assert bundle['resumed'] is True and bundle['total_trace_lines'] == 9
    latest = latest_by_unit(lines)
    assert len(latest) == 9
    assert all(line['final']['failure_kind'] is None or line['final']['failure_kind']
               != 'provider_error' for line in latest.values())


def test_resume_never_rewrites_historical_lines(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    before = (out / 'traces.jsonl').read_text(encoding='utf-8')
    run_cli(out, '--resume')
    after = (out / 'traces.jsonl').read_text(encoding='utf-8')
    assert after.startswith(before)         # append-only audit history
    assert len(read_records(out / 'traces.jsonl')) == 3


# ---------------------------------------------------------------------------
# 2. Output-directory protection
# ---------------------------------------------------------------------------

def test_refuses_to_clobber_nonempty_output_dir(tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'traces.jsonl').write_text('{"historical": true}\n', encoding='utf-8')
    with pytest.raises(ValueError, match=r'--resume.*--overwrite|--overwrite.*--resume'):
        run_cli(out)
    assert (out / 'traces.jsonl').read_text(encoding='utf-8') == '{"historical": true}\n'


def test_overwrite_clears_old_artifacts_and_reruns(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    assert len(read_records(out / 'traces.jsonl')) == 3
    run_cli(out, '--overwrite')
    lines = read_records(out / 'traces.jsonl')
    assert len(lines) == 3                  # erased, not appended
    assert (out / 'report.json').exists() and (out / 'report.md').exists()
    progress = json.loads((out / 'progress.json').read_text(encoding='utf-8'))
    assert progress['completed'] == 3 and progress['resumed'] is False


def test_resume_and_overwrite_are_mutually_exclusive(tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'traces.jsonl').write_text('{"historical": true}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='mutually exclusive'):
        run_cli(out, '--resume', '--overwrite')


def test_empty_traces_file_allows_fresh_run(tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'traces.jsonl').touch()          # empty: not "non-empty"
    assert run_cli(out) == 0
    assert len(read_records(out / 'traces.jsonl')) == 3


# ---------------------------------------------------------------------------
# 3. Resume skip policy, dedupe and metadata
# ---------------------------------------------------------------------------

def test_resume_of_complete_run_skips_everything(tmp_path, capsys):
    out = tmp_path / 'out'
    run_cli(out)
    code = run_cli(out, '--resume')
    assert code == 0
    assert len(read_records(out / 'traces.jsonl')) == 3
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['resumed'] is True and report['total_trace_lines'] == 3
    stderr = capsys.readouterr().err
    assert 'resume:' in stderr and 'already complete' in stderr


def test_fresh_run_report_metadata(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['resumed'] is False and report['total_trace_lines'] == 3
    assert report['commit_mismatch_allowed'] is False


def test_resume_reruns_provider_error_and_appends(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    fail_key = (SCENARIO_A, 'vanilla_llm', 1, 0)
    monkeypatch.setattr(runner_module, 'MockLLMProvider', flaky_mock_provider({fail_key}))
    run_cli(out, '--samples', '3')
    lines = read_records(out / 'traces.jsonl')
    assert len(lines) == 9
    failed = [line for line in lines if line['final']['failure_kind'] == 'provider_error']
    assert len(failed) == 1 and failed[0]['sample_index'] == 1
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['views']['gate_raw_pass_rate']['vanilla_llm']['failure_kinds'] == {
        'provider_error': 1}

    # resume with the outage over: the provider_error unit re-runs, appended at the end
    monkeypatch.undo()
    code = run_cli(out, '--resume', '--samples', '3')
    assert code == 0
    lines = read_records(out / 'traces.jsonl')
    assert len(lines) == 10                 # 9 historical + 1 re-run appended
    rerun = lines[-1]
    assert (rerun['arm'], rerun['sample_index']) == ('vanilla_llm', 1)
    # the re-run produced a real model output (mock sample 1 is a gate-failing plan):
    # never a provider_error, so the next resume will keep it
    assert rerun['final']['failure_kind'] == 'gate_failure'
    assert rerun['final']['native_valid'] is False
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['resumed'] is True and report['total_trace_lines'] == 10
    # dedupe keeps the last record per unit: the provider_error is gone from the report
    assert report['views']['gate_raw_pass_rate']['vanilla_llm']['failure_kinds'] == {
        'gate_failure': 1}
    assert report['views']['gate_raw_pass_rate']['vanilla_llm']['passed'] == 2


def test_resume_skip_provider_errors_strictly_skips(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    fail_key = (SCENARIO_A, 'vanilla_llm', 1, 0)
    monkeypatch.setattr(runner_module, 'MockLLMProvider', flaky_mock_provider({fail_key}))
    run_cli(out, '--samples', '3')
    assert len(read_records(out / 'traces.jsonl')) == 9
    code = run_cli(out, '--resume', '--skip-provider-errors', '--samples', '3')
    assert code == 0
    lines = read_records(out / 'traces.jsonl')
    assert len(lines) == 9                  # nothing re-run
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['views']['gate_raw_pass_rate']['vanilla_llm']['failure_kinds'] == {
        'provider_error': 1}
    assert report['resumed'] is True and report['total_trace_lines'] == 9


def test_resume_skips_schema_error_units_too(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    bad_key = (SCENARIO_A, 'vanilla_llm', 1, 0)
    monkeypatch.setattr(runner_module, 'MockLLMProvider', garbage_mock_provider({bad_key}))
    run_cli(out, '--samples', '3')
    lines = read_records(out / 'traces.jsonl')
    assert [line for line in lines
            if line['final']['failure_kind'] == 'schema_error'] != []
    run_cli(out, '--resume', '--samples', '3')
    assert len(read_records(out / 'traces.jsonl')) == 9    # schema_error is real output: kept


def test_dedup_uses_last_record_and_stable_sort(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    fail_key = (SCENARIO_A, 'vanilla_llm', 1, 0)
    monkeypatch.setattr(runner_module, 'MockLLMProvider', flaky_mock_provider({fail_key}))
    run_cli(out, '--samples', '3')
    monkeypatch.undo()
    run_cli(out, '--resume', '--samples', '3')
    records = run_ablation(RunConfig(mode='mock', samples=3, arms=ARMS,
                                     scenario_ids=(SCENARIO_A,), output_dir=str(out),
                                     resume=True))['records']
    keys = [(record.scenario_id, record.arm, record.sample_index) for record in records]
    assert keys == sorted(keys)
    assert len(keys) == len(set(keys)) == 9
    rerun = [record for record in records
             if record.arm == 'vanilla_llm' and record.sample_index == 1][0]
    # last record wins: the fresh gate_failure replaces the historical provider_error
    assert rerun.native_valid is False and rerun.failure_kind == 'gate_failure'


# ---------------------------------------------------------------------------
# 4. Fingerprint + git-commit validation
# ---------------------------------------------------------------------------

def _rewrite_lines(path, lines):
    """Rewrite a traces.jsonl in place (used to simulate legacy/corrupt baselines)."""
    Path(path).write_text(''.join(json.dumps(line, sort_keys=True, separators=(',', ':'),
                                              ensure_ascii=False) + '\n' for line in lines),
                          encoding='utf-8')


def _mutate_first_line(out, mutate):
    path = out / 'traces.jsonl'
    lines = read_records(path)
    mutate(lines[0])
    _rewrite_lines(path, lines)


def test_resume_rejects_max_rounds_mismatch(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    with pytest.raises(ValueError, match='max_rounds'):
        run_cli(out, '--resume', '--max-rounds', '2')


def test_resume_rejects_tail_trigger_mismatch(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    with pytest.raises(ValueError, match='tail_trigger_minutes'):
        run_cli(out, '--resume', '--tail-trigger-minutes', '45')


def test_resume_rejects_mode_mismatch(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    _mutate_first_line(out, lambda line: line['run'].__setitem__('mode', 'live'))
    with pytest.raises(ValueError, match="mode.*expected 'mock'.*'live'"):
        run_cli(out, '--resume')


def test_resume_rejects_provider_mismatch(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    _mutate_first_line(out, lambda line: line['run'].__setitem__('provider', 'minimax'))
    with pytest.raises(ValueError, match='provider'):
        run_cli(out, '--resume')


def test_resume_rejects_model_mismatch(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    _mutate_first_line(out, lambda line: line['run'].__setitem__('model', 'other-model'))
    with pytest.raises(ValueError, match='model'):
        run_cli(out, '--resume')


def test_resume_rejects_fixture_sha_mismatch(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    def mutate(line):
        line['run']['fingerprints']['fixture_sha256'][SCENARIO_A] = '0' * 64
    _mutate_first_line(out, mutate)
    with pytest.raises(ValueError, match='fixture_sha256'):
        run_cli(out, '--resume')


def test_resume_rejects_missing_fingerprint_field(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    def mutate(line):
        del line['run']['config']['tail_trigger_minutes']
    _mutate_first_line(out, mutate)
    with pytest.raises(ValueError, match='tail_trigger_minutes'):
        run_cli(out, '--resume')


def test_resume_rejects_git_commit_mismatch_by_default(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    _mutate_first_line(out,
                       lambda line: line['run']['fingerprints'].__setitem__('git_commit',
                                                                            'deadbeef'))
    with pytest.raises(ValueError, match='commit'):
        run_cli(out, '--resume')


def test_resume_mixed_string_and_missing_commit_rejects_cleanly(tmp_path):
    """R1 regression: mixed string commits and missing git_commit never raise TypeError.

    One historical line carries a foreign commit string, another lacks
    ``run.fingerprints.git_commit`` entirely (``None``); sorting the mismatch
    set must produce the friendly ValueError, not a bare TypeError.
    """
    out = tmp_path / 'out'
    run_cli(out)
    path = out / 'traces.jsonl'
    lines = read_records(path)
    lines[0]['run']['fingerprints']['git_commit'] = 'deadbeef'
    del lines[1]['run']['fingerprints']['git_commit']
    _rewrite_lines(path, lines)
    with pytest.raises(ValueError, match='git commit mismatch'):
        run_cli(out, '--resume')       # TypeError is not a ValueError: this asserts both


def test_resume_mixed_string_and_missing_commit_allow_flag(tmp_path, capsys):
    out = tmp_path / 'out'
    run_cli(out)
    path = out / 'traces.jsonl'
    lines = read_records(path)
    lines[0]['run']['fingerprints']['git_commit'] = 'deadbeef'
    del lines[1]['run']['fingerprints']['git_commit']
    _rewrite_lines(path, lines)
    code = run_cli(out, '--resume', '--allow-commit-mismatch')
    assert code == 0
    stderr = capsys.readouterr().err
    assert 'WARNING' in stderr and 'deadbeef' in stderr and '<missing>' in stderr
    assert len(read_records(out / 'traces.jsonl')) == 3   # resume stayed append-only
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['commit_mismatch_allowed'] is True
    assert 'deadbeef' in report['observed_git_commits']
    assert all(isinstance(commit, str) and commit
               for commit in report['observed_git_commits'])


def test_allow_commit_mismatch_warns_and_records(tmp_path, capsys):
    out = tmp_path / 'out'
    run_cli(out)
    _mutate_first_line(out,
                       lambda line: line['run']['fingerprints'].__setitem__('git_commit',
                                                                            'deadbeef'))
    code = run_cli(out, '--resume', '--allow-commit-mismatch')
    assert code == 0
    stderr = capsys.readouterr().err
    assert 'WARNING' in stderr and 'deadbeef' in stderr
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['commit_mismatch_allowed'] is True
    assert 'deadbeef' in report['observed_git_commits']


def test_commit_mismatch_flag_without_mismatch_is_not_recorded(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    run_cli(out, '--resume', '--allow-commit-mismatch')
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['commit_mismatch_allowed'] is False


def test_resume_rejects_corrupt_trace_line_with_line_number(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    with (out / 'traces.jsonl').open('a', encoding='utf-8') as handle:
        handle.write('{"broken json...,\n')
    with pytest.raises(ValueError, match=r'traces.jsonl:4.*corrupt'):
        run_cli(out, '--resume')


def test_resume_ignores_blank_lines(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    with (out / 'traces.jsonl').open('a', encoding='utf-8') as handle:
        handle.write('\n\n')
    assert run_cli(out, '--resume') == 0
    assert len(read_records(out / 'traces.jsonl')) == 3


def test_read_trace_lines_contract(tmp_path):
    path = tmp_path / 'traces.jsonl'
    path.write_text('{"a": 1}\n\n  \nnot json\n', encoding='utf-8')
    with pytest.raises(ValueError, match=':4'):
        read_trace_lines(path)
    path.write_text('{"a": 1}\n   \n', encoding='utf-8')
    assert read_trace_lines(path) == [{'a': 1}]


# ---------------------------------------------------------------------------
# 5. Bounded concurrency and determinism
# ---------------------------------------------------------------------------

def test_concurrency_zero_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='--concurrency'):
        run_cli(tmp_path / 'out', '--concurrency', '0')
    with pytest.raises(ValueError, match='--concurrency'):
        run_ablation(RunConfig(mode='mock', samples=1, scenario_ids=(SCENARIO_A,),
                               concurrency=0))


def test_concurrency_is_bounded(tmp_path):
    registry = ArmRegistry()
    registry.register('instinctive', InstinctiveArm)
    registry.register('rooster_full', RoosterFullArm)
    lock = threading.Lock()
    active = {'n': 0, 'max': 0}

    class Slow(VanillaLLMArm):
        def plan(self, request, tools):
            with lock:
                active['n'] += 1
                active['max'] = max(active['max'], active['n'])
            time.sleep(0.05)
            with lock:
                active['n'] -= 1
            return super().plan(request, tools)

    registry.register('vanilla_llm', Slow)
    bundle = run_ablation(RunConfig(mode='mock', samples=3, arms=('vanilla_llm',),
                                    scenario_ids=(SCENARIO_A,), registry=registry,
                                    concurrency=3))
    assert len(bundle['records']) == 3
    assert active['max'] == 3               # all three units truly overlapped


def test_instinctive_baseline_computed_once_per_scenario(tmp_path, monkeypatch):
    """Issue #36 B1: the scenario baseline is simulated exactly once per scenario.

    Contract after B1: the runner builds the shared InstinctiveArm result
    from the ``fallback`` computed in the scenario loop, so the fallback-
    profile simulation (planner view, full horizon, default SOL trigger) runs
    exactly once per scenario across BOTH the runner seam and the arms seam
    (before B1 it ran twice per scenario: fallback + ``InstinctiveArm.plan``).
    """
    calls = {'simulate': 0}
    lock = threading.Lock()
    real_simulate = runner_module.simulate_instinctive_schedule

    def counting_simulate(snapshot, **kwargs):
        if (kwargs.get('horizon_hours') == 120.0
                and kwargs.get('sol_trigger_minutes', 30.0) == 30.0):
            with lock:
                calls['simulate'] += 1
        return real_simulate(snapshot, **kwargs)

    monkeypatch.setattr(runner_module, 'simulate_instinctive_schedule', counting_simulate)
    import rooster_eval.ablation.arms as arms_module
    monkeypatch.setattr(arms_module, 'simulate_instinctive_schedule', counting_simulate)
    bundle = run_ablation(RunConfig(mode='mock', samples=3, arms=ARMS,
                                    scenario_ids=(SCENARIO_A, SCENARIO_B), concurrency=3))
    assert calls['simulate'] == 2           # once per scenario, never per sample, never doubled
    instinctive = [record for record in bundle['records'] if record.arm == 'instinctive']
    assert len(instinctive) == 6
    assert all(record.evaluated_blocks == record.native_blocks for record in instinctive)
    distinct_plans = {json.dumps(record.evaluated_blocks, sort_keys=True)
                      for record in instinctive}
    assert len(distinct_plans) == 2


def test_concurrent_report_is_byte_identical_to_serial(tmp_path):
    def run(out, concurrency):
        return ablation_cli.main(['run', '--mode', 'mock', '--samples', '2',
                                  '--scenarios', f'{SCENARIO_A},{SCENARIO_B}',
                                  '--output-dir', str(out), '--concurrency', concurrency])

    serial_out, parallel_out = tmp_path / 'serial', tmp_path / 'parallel'
    assert run(serial_out, '1') == 0
    assert run(parallel_out, '3') == 0

    def normalized_report(path):
        report = json.loads(path.read_text(encoding='utf-8'))
        # concurrency is honest run metadata; the views themselves must be identical
        report['config'].pop('concurrency', None)
        return json.dumps(report, sort_keys=True)

    assert (normalized_report(serial_out / 'report.json')
            == normalized_report(parallel_out / 'report.json'))

    def normalized(out):
        lines = read_records(out / 'traces.jsonl')
        for line in lines:
            line.pop('wall_clock_utc')          # the only honest run-to-run difference
            line['run']['config'].pop('concurrency', None)
        return sorted(json.dumps(line, sort_keys=True) for line in lines)

    assert normalized(serial_out) == normalized(parallel_out)


def test_concurrent_stderr_progress_indices_are_unique(tmp_path, capsys):
    """R1 regression: [k/total] indices are snapshotted under the progress lock.

    Reading ``len(self._status)`` outside the lock could duplicate or skip a
    stderr index under concurrency; with the fix the indices must form the
    exact permutation 1..N.
    """
    out = tmp_path / 'out'
    assert ablation_cli.main(['run', '--mode', 'mock', '--samples', '2',
                              '--scenarios', f'{SCENARIO_A},{SCENARIO_B}',
                              '--output-dir', str(out), '--concurrency', '3']) == 0
    stderr_lines = [line for line in capsys.readouterr().err.splitlines()
                    if line.startswith('[')]
    assert len(stderr_lines) == 12
    indices = sorted(int(line[1:].split('/')[0]) for line in stderr_lines)
    assert indices == list(range(1, 13))   # every index exactly once, in some order


def test_concurrent_sibling_failures_all_reported_to_stderr(tmp_path, capsys):
    """R1 regression: sibling unit failures are summarized on stderr, none swallowed."""
    out = tmp_path / 'out'
    registry = ArmRegistry()
    registry.register('instinctive', InstinctiveArm)

    class CrashyVanilla(VanillaLLMArm):
        def plan(self, request, tools):
            if request.sample_index == 1:
                raise RuntimeError('crash A')
            return super().plan(request, tools)

    class CrashyRooster(RoosterFullArm):
        def plan(self, request, tools):
            if request.sample_index == 2:
                raise RuntimeError('crash B')
            return super().plan(request, tools)

    registry.register('vanilla_llm', CrashyVanilla)
    registry.register('rooster_full', CrashyRooster)
    with pytest.raises(RuntimeError):
        run_ablation(RunConfig(mode='mock', samples=3, arms=ARMS, scenario_ids=(SCENARIO_A,),
                               registry=registry, output_dir=str(out), concurrency=3))
    err = capsys.readouterr().err
    assert 'crash A' in err and 'crash B' in err
    assert err.count('failed: RuntimeError') >= 2
    # completed units are still persisted before the run aborts
    assert len(read_records(out / 'traces.jsonl')) >= 7


def test_streaming_run_report_matches_in_memory_run(tmp_path):
    """Same data through the streaming path and the legacy in-memory path."""
    out = tmp_path / 'stream'
    streamed = run_ablation(RunConfig(mode='mock', samples=1, arms=ARMS,
                                      scenario_ids=(SCENARIO_A,), output_dir=str(out)))
    legacy_bundle = run_ablation(RunConfig(mode='mock', samples=1, arms=ARMS,
                                           scenario_ids=(SCENARIO_A,)))
    legacy = write_outputs(legacy_bundle, tmp_path / 'legacy')
    assert streamed['report'] == legacy['report']


def test_write_outputs_refuses_to_rewrite_streaming_traces(tmp_path):
    out = tmp_path / 'out'
    bundle = run_ablation(RunConfig(mode='mock', samples=1, arms=ARMS,
                                    scenario_ids=(SCENARIO_A,), output_dir=str(out)))
    with pytest.raises(ValueError, match='streaming'):
        write_outputs(bundle, tmp_path / 'elsewhere')


# ---------------------------------------------------------------------------
# 6. progress.json contract and stderr progress lines
# ---------------------------------------------------------------------------

def test_progress_json_contract(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    progress = json.loads((out / 'progress.json').read_text(encoding='utf-8'))
    assert progress['completed'] == 3 and progress['total'] == 3
    assert progress['by_arm'] == {'instinctive': 1, 'vanilla_llm': 1, 'rooster_full': 1}
    assert progress['by_scenario'] == {SCENARIO_A: 3}
    assert progress['status_counts']['passed'] == 3
    assert progress['status_counts']['gate_failure'] == 0
    assert progress['elapsed_seconds'] >= 0.0
    assert progress['resumed'] is False and progress['updated_at']
    assert not (out / 'progress.json.tmp').exists()


def test_progress_json_updated_during_run(tmp_path, monkeypatch):
    """progress.json must exist and be complete before run_ablation returns."""
    out = tmp_path / 'out'
    seen = []
    real_complete = runner_module._OutputSink.complete

    def spy_complete(self, record, line, duration):
        real_complete(self, record, line, duration)
        progress = json.loads((out / 'progress.json').read_text(encoding='utf-8'))
        seen.append(progress['completed'])

    monkeypatch.setattr(runner_module._OutputSink, 'complete', spy_complete)
    run_cli(out)
    assert seen == [1, 2, 3]


def test_progress_json_counts_not_double_counted_after_rerun(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    fail_key = (SCENARIO_A, 'vanilla_llm', 1, 0)
    monkeypatch.setattr(runner_module, 'MockLLMProvider', flaky_mock_provider({fail_key}))
    run_cli(out, '--samples', '3')
    progress = json.loads((out / 'progress.json').read_text(encoding='utf-8'))
    assert progress['status_counts']['provider_error'] == 1
    assert progress['status_counts']['passed'] == 8
    assert progress['completed'] == 9

    monkeypatch.undo()
    run_cli(out, '--resume', '--samples', '3')
    progress = json.loads((out / 'progress.json').read_text(encoding='utf-8'))
    assert progress['completed'] == 9       # rerun replaces, never duplicates
    assert progress['status_counts']['provider_error'] == 0
    assert progress['status_counts']['passed'] == 8
    assert progress['status_counts']['gate_failure'] == 1


def test_stderr_progress_line_format(tmp_path, capsys):
    out = tmp_path / 'out'
    run_cli(out)
    stderr_lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert len(stderr_lines) == 3
    assert stderr_lines[-1].startswith('[3/3]')
    assert SCENARIO_A in stderr_lines[-1] and 'rooster_full' in stderr_lines[-1]
    assert ' s=0 | ' in stderr_lines[-1]
    assert 'rounds=' in stderr_lines[-1] and 'elapsed=' in stderr_lines[-1]


# ---------------------------------------------------------------------------
# 7. Legacy trace compatibility (schema version stays, new fields optional)
# ---------------------------------------------------------------------------

def test_legacy_trace_without_new_fields_resumes_cleanly(tmp_path):
    out = tmp_path / 'out'
    run_cli(out)
    path = out / 'traces.jsonl'
    lines = read_records(path)
    for line in lines:                      # simulate a 967e3f48 baseline: no attempts
        for round_record in line.get('rounds', []):
            round_record.pop('attempts', None)
    path.write_text(''.join(json.dumps(line, sort_keys=True, separators=(',', ':'),
                                       ensure_ascii=False) + '\n' for line in lines),
                    encoding='utf-8')
    bundle = run_ablation(RunConfig(mode='mock', samples=1, arms=ARMS,
                                    scenario_ids=(SCENARIO_A,), output_dir=str(out),
                                    resume=True))
    assert bundle['resumed'] is True and bundle['total_trace_lines'] == 3
    assert len(bundle['records']) == 3      # no fields lost, no crash


def test_legacy_round_records_default_attempts_to_one():
    from rooster_eval.ablation.arms import round_attempts
    assert round_attempts({'round_index': 0, 'kind': 'llm'}) == 1
    assert round_attempts({'attempts': 4}) == 4
    assert round_attempts({'attempts': 0}) == 1
    assert round_attempts({'attempts': None}) == 1
    assert round_attempts({'attempts': '3'}) == 1


# ---------------------------------------------------------------------------
# 8. CLI surface
# ---------------------------------------------------------------------------

def test_no_report_subcommand_exists():
    parser = ablation_cli.build_parser()
    subparsers = [action for action in parser._actions
                  if isinstance(action, argparse._SubParsersAction)]
    # Issue #31 adds the read-only rooster-panel-v1 export; a standalone
    # ``report`` subcommand remains deliberately absent.
    assert set(subparsers[0].choices) == {'extract', 'run', 'export-panel-data'}
    assert 'report' not in subparsers[0].choices
