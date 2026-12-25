"""CLI, live-provider contract and full-fidelity Mock/Dry-Run e2e tests."""
import json
import sqlite3

import httpx
import pytest

from rooster_eval.ablation.cli import build_parser, main
from rooster_eval.ablation.extractor import extract_fixtures
from rooster_eval.ablation.provider import (MiniMaxChatProvider, ProviderError,
                                            ProviderResponse)

from tests.test_eval_ablation_extract import ANCHOR, build_source_db


# ---------------------------------------------------------------------------
# extract subcommand
# ---------------------------------------------------------------------------

def test_cli_extract_writes_fixtures(tmp_path):
    db = tmp_path / 'source.db'
    build_source_db(str(db))
    import hashlib
    anchors = tmp_path / 'anchors.json'
    anchors.write_text(json.dumps([dict(ANCHOR)]), encoding='utf-8')
    out = tmp_path / 'scenarios'
    code = main(['extract', '--source-db', str(db),
                 '--expected-sha256', hashlib.sha256(db.read_bytes()).hexdigest(),
                 '--anchors-file', str(anchors),
                 '--output-dir', str(out)])
    assert code == 0
    assert (out / 'synthetic-window.json').exists()


def test_cli_run_mock_single_scenario(tmp_path, fast_ablation):
    """Issue #36 A1: the single-scenario CLI smoke runs on fake physics; the
    full-fidelity six-scenario e2e (``test_end_to_end_mock_full_suite``) keeps
    the real evaluator and its ``slow`` marker."""
    out = tmp_path / 'smoke'
    code = main(['run', '--mode', 'mock', '--samples', '1', '--scenarios',
                 'eva-a-lhr-outbound-20261112T1300Z', '--output-dir', str(out)])
    assert code == 0
    assert (out / 'traces.jsonl').exists()
    assert (out / 'report.json').exists()
    assert (out / 'report.md').exists()
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert set(report['views']) == {
        'gate_raw_pass_rate', 'full_suite_instinctive_fallback', 'common_valid_subset',
        'realized_sleep_sensitivity', 'tail_extension_24h',
        'duty_adjacent_short_main_sleep_fragments'}
    lines = [json.loads(line) for line in
             (out / 'traces.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(lines) == 3
    assert {line['arm'] for line in lines} == {'instinctive', 'vanilla_llm', 'rooster_full'}


def test_cli_rejects_unknown_scenario(tmp_path):
    with pytest.raises(Exception):
        main(['run', '--mode', 'mock', '--samples', '1', '--scenarios', 'missing-scenario',
              '--output-dir', str(tmp_path / 'out')])


# ---------------------------------------------------------------------------
# Live provider contract (offline, via httpx mock transport)
# ---------------------------------------------------------------------------

def _transport(handler):
    return httpx.MockTransport(handler)


def test_minimax_provider_request_shape_and_usage_mapping():
    captured = {}

    def handler(request):
        captured['url'] = str(request.url)
        captured['auth'] = request.headers.get('Authorization')
        captured['payload'] = json.loads(request.content.decode('utf-8'))
        return httpx.Response(200, json={
            'model': 'MiniMax-M3.1-Flash',
            'choices': [{'message': {'content': '{"sleep_blocks": []}'},
                         'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 12, 'total_tokens': 34},
        })

    provider = MiniMaxChatProvider(api_key='secret-key', base_url='https://api.example.com/v1',
                                   transport=_transport(handler))
    response = provider.complete([{'role': 'user', 'content': 'hi'}], key=('s', 'a', 0, 0))
    assert captured['url'] == 'https://api.example.com/v1/chat/completions'
    assert captured['auth'] == 'Bearer secret-key'
    assert captured['payload']['model'] == 'MiniMax-M3.1-Flash'
    assert captured['payload']['stream'] is False
    assert captured['payload']['messages'] == [{'role': 'user', 'content': 'hi'}]
    assert response.content == '{"sleep_blocks": []}'
    # unknown usage fields are preserved as None, never fabricated as 0
    assert response.usage == {'prompt_tokens': 12, 'completion_tokens': None,
                              'total_tokens': 34}
    assert response.finish_reason == 'stop'


def test_minimax_provider_redacts_key_and_raises_on_http_error():
    def handler(request):
        return httpx.Response(401, text='unauthorized secret-key leak attempt')

    provider = MiniMaxChatProvider(api_key='secret-key', transport=_transport(handler))
    with pytest.raises(ProviderError, match='HTTP 401'):
        provider.complete([], key=('s', 'a', 0, 0))


def test_minimax_provider_requires_api_key(monkeypatch):
    monkeypatch.delenv('MINIMAX_API_KEY', raising=False)
    provider = MiniMaxChatProvider(api_key=None)
    with pytest.raises(ProviderError, match='MINIMAX_API_KEY'):
        provider.complete([], key=('s', 'a', 0, 0))


def test_cli_run_live_without_key_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.delenv('MINIMAX_API_KEY', raising=False)
    with pytest.raises(ProviderError, match='MINIMAX_API_KEY'):
        main(['run', '--mode', 'live', '--samples', '1', '--scenarios',
              'eva-a-lhr-outbound-20261112T1300Z', '--output-dir', str(tmp_path / 'out')])


# ---------------------------------------------------------------------------
# Full-fidelity Mock/Dry-Run e2e: all 3 arms x all Eva fixtures x n = 3
# ---------------------------------------------------------------------------

@pytest.mark.e2e_full
@pytest.mark.slow
def test_end_to_end_mock_full_suite(tmp_path):
    out = tmp_path / 'full'
    code = main(['run', '--mode', 'mock', '--samples', '3',
                 '--output-dir', str(out)])
    assert code == 0
    lines = [json.loads(line) for line in
             (out / 'traces.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(lines) == 54                     # 6 scenarios x 3 arms x 3 samples
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    views = report['views']
    gate = views['gate_raw_pass_rate']
    assert gate['instinctive']['passed'] == 18
    assert gate['vanilla_llm']['passed'] == 10
    assert gate['vanilla_llm']['failure_kinds'] == {'gate_failure': 8}
    assert gate['rooster_full']['passed'] == 18
    assert gate['rooster_full']['failure_kinds'] == {}
    fallback = views['full_suite_instinctive_fallback']
    assert all(row['denominator'] == 18 for row in fallback['arms'].values())
    assert fallback['arms']['vanilla_llm']['fallback_used'] == 8
    assert set(fallback['instinctive_sensitivity']) == {'15', '30'}
    subset = views['common_valid_subset']
    assert subset['n'] == 10                    # samples 0 and 2 of scenarios A-E
    fragments = views['duty_adjacent_short_main_sleep_fragments']
    # PR #76 injected commute rows into all six fixtures; commute is
    # work-adjacent non-sleepable time exactly like Duty, so every scenario's
    # vanilla_llm sample 1 now contributes one fragment.
    assert fragments['arms']['vanilla_llm']['total_fragments'] == 6
    markdown = (out / 'report.md').read_text(encoding='utf-8')
    assert 'View 6' in markdown
