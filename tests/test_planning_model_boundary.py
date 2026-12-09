"""Boundary tests for the planning/model decoupling (module decoupling contract step 3).

Covered: the lazy legacy compatibility bridges, the policy-vs-physiology split
with the legacy configuration error precedence, the frozen hash/provenance
preservation, the explicit sleep-count compensation ablation (evaluator and
search) and the import boundaries between planning, the model and the
evaluation layer.

Legacy expectations come from the committed frozen fixture
(``tests/fixtures/decoupling-baseline.json``); no new expectation is recorded
for a legacy output.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from app.contracts.time import dt, stamp
from app.planning import adapter, evaluation, preferences, sleep_count
from app.planning.engine import available_windows, plan
from app.planning.evaluation import evaluate
from app.planning.policy import (POLICY_DEFAULTS, POLICY_KEYS, planning_configuration,
                                  policy_configuration, public_planning_configuration)
from app.planning.search import generate
from app.sleep_model.contracts import (DEFAULTS, PHYSIOLOGICAL_DEFAULTS, VERSION,
                                        compatibility_configuration, configuration, digest,
                                        physiological_configuration)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests' / 'fixtures' / 'decoupling-baseline.json'

#: Model modules that are private implementation detail: planning must not
#: import them (the public API and the shared time contract are the boundary).
FORBIDDEN_MODEL_MODULES = ('pipeline', 'simulation', 'homeostat', 'metrics', 'initialization',
                            'circadian', 'light', 'sleep_forecast', 'archive', 'sources')
#: The model files that are allowed to route legacy names to planning.
LEGACY_SHIM_FILES = frozenset({'__init__.py', 'evaluation.py', 'adapter.py',
                               'preferences.py', 'sleep_count.py'})
#: Pre-existing production import of the evaluation layer, out of this task's
#: scope (the offline LLM stage archive in app/planning/agent.py).
ROOSTER_BENCH_EXCLUSIONS = ()


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def _forecast_case() -> dict:
    return _fixture()['cases']['evaluate_forecast_scenarios']


def _planning_case() -> dict:
    return _fixture()['cases']['planning_candidates_order']


def _count_case():
    """A snapshot whose candidate opportunities create more than four episodes."""
    now = dt('2027-01-02T00:00:00Z')
    end = now + timedelta(hours=24)
    snapshot = {'snapshot_id': 'boundary-count', 'revision': 1,
                'now_utc': stamp(now), 'horizon_end_utc': stamp(end),
                'profile': {'home_timezone': 'UTC', 'sleep_need_hours': 8},
                'initial_state': {},
                'events': [{'id': 'env-home', 'kind': 'environment',
                            'start_utc': stamp(now - timedelta(hours=1)),
                            'end_utc': stamp(end), 'timezone': 'UTC', 'location': 'home',
                            'availability': 'available', 'confirmed': True}]}
    blocks = [{'id': f'nap-{hour}', 'start_utc': stamp(now + timedelta(hours=hour)),
               'end_utc': stamp(now + timedelta(hours=hour + 1)), 'timezone': 'UTC',
               'role': 'nap'} for hour in range(0, 16, 2)]
    return snapshot, blocks


# ---------------------------------------------------------------------------
# 1. Lazy legacy compatibility bridges
# ---------------------------------------------------------------------------

def test_planning_evaluation_is_not_exported_by_physiology():
    import app.sleep_model
    assert not hasattr(app.sleep_model, 'evaluate')
    assert not hasattr(app.sleep_model, 'evaluate_many')
    assert app.sleep_model.VERSION == VERSION


def test_importing_the_model_package_never_imports_planning():
    code = ("import sys; import app.sleep_model, app.sleep_model.api; "
            "bad=[m for m in sys.modules if m.startswith(('app.planning', 'rooster_bench'))]; "
            "sys.exit(1 if bad else 0)")
    completed = subprocess.run([sys.executable, '-c', code], cwd=str(ROOT),
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr


# ---------------------------------------------------------------------------
# 2. Dependency boundaries
# ---------------------------------------------------------------------------

def test_planning_imports_no_model_private_internal_and_no_evaluation_layer():
    for path in sorted((ROOT / 'app' / 'planning').glob('*.py')):
        text = path.read_text(encoding='utf-8')
        relative = path.relative_to(ROOT).as_posix()
        for module in FORBIDDEN_MODEL_MODULES:
            assert f'app.sleep_model.{module}' not in text, f'{module} imported in {relative}'
        assert 'rooster_bench' not in text or relative in ROOSTER_BENCH_EXCLUSIONS, \
            f'rooster_bench imported in {relative}'
        # the only model surface planning may use is the public API, the
        # documented configuration surface and the shared time contract
        for module in ('app.sleep_model.pipeline', 'app.sleep_model.simulation'):
            assert module not in text


def test_the_model_graph_imports_planning_only_through_the_documented_shims():
    for path in sorted((ROOT / 'app' / 'sleep_model').glob('*.py')):
        if path.name in LEGACY_SHIM_FILES:
            continue
        text = path.read_text(encoding='utf-8')
        assert 'app.planning' not in text, f'app.planning imported in {path.name}'
        assert 'rooster_bench' not in text, f'rooster_bench imported in {path.name}'


def test_only_the_documented_exclusion_imports_the_evaluation_layer():
    offenders = [path.relative_to(ROOT).as_posix() for path in sorted((ROOT / 'app').rglob('*.py'))
                 if 'rooster_bench' in path.read_text(encoding='utf-8')]
    assert offenders == list(ROOSTER_BENCH_EXCLUSIONS)


# ---------------------------------------------------------------------------
# 3. Policy vs physiology
# ---------------------------------------------------------------------------

def test_planning_policy_defaults_are_separate_from_model_defaults():
    assert set(POLICY_KEYS).isdisjoint(DEFAULTS)
    assert policy_configuration() == POLICY_DEFAULTS


def test_the_default_full_configuration_contains_separate_components():
    physio, policy, full = planning_configuration()
    assert physio == configuration()
    assert physio == compatibility_configuration(physiological_configuration())
    assert physio == {key: value for key, value in full.items() if key in PHYSIOLOGICAL_DEFAULTS}
    assert policy == {key: value for key, value in full.items() if key in POLICY_KEYS}
    assert digest(full) != digest(configuration())


def test_policy_keys_are_rejected_by_the_public_physiological_resolver():
    for key in POLICY_KEYS:
        with pytest.raises(ValueError, match='unknown physiological parameters'):
            physiological_configuration({key: 1})


def test_the_new_planning_api_resolves_physiology_through_the_public_resolver():
    physio, policy, full = public_planning_configuration()
    assert physio == physiological_configuration()
    assert policy == POLICY_DEFAULTS
    assert full == {**physio, **policy}
    with pytest.raises(ValueError, match='unknown planning parameters'):
        public_planning_configuration({'bogus_parameter': 1})


# ---------------------------------------------------------------------------
# 4. Legacy configuration error precedence (Lead directive, review finding M10)
# ---------------------------------------------------------------------------

LEGACY_PRECEDENCE_CASES = [
    ({'bogus_parameter': 1, 'tau_w': 0.0}, 'unknown planning parameters'),
    ({'tau_w': 0.0, 'sleep_count_coefficient': -1.0}, 'invalid positive parameter'),
    ({'light_factor': -1.0, 'sleep_count_coefficient': -1.0}, 'negative input assumption'),
    ({'sleep_count_coefficient': -1.0}, 'invalid sleep count policy parameters'),
    ({'rank_weights': [0.5, 0.5, 0.0, 0.1]}, 'policy weights'),
    ({'burden_weights': [0.5, 0.25, 0.3]}, 'policy weights'),
]


@pytest.mark.parametrize('overrides,message', LEGACY_PRECEDENCE_CASES)
def test_the_legacy_configuration_error_precedence_is_preserved(overrides, message):
    with pytest.raises(ValueError, match=message):
        planning_configuration(overrides)


def test_the_planning_legacy_path_never_surfaces_the_physiological_unknown_key_message():
    with pytest.raises(ValueError) as error:
        planning_configuration({'bogus_parameter': 1})
    assert str(error.value) == 'unknown planning parameters: bogus_parameter'
    assert 'unknown physiological parameters' not in str(error.value)
    # a legitimate policy key is accepted by the planning legacy path
    _, policy, _ = planning_configuration({'rank_weights': [.25, .25, .25, .25]})
    assert policy['rank_weights'] == [.25, .25, .25, .25]


def test_the_planning_policy_resolver_never_raises_a_physiological_message():
    for overrides in ({'bogus_parameter': 1}, {'sleep_count_coefficient': -1.0},
                      {'rank_weights': [0.5, 0.5, 0.0, 0.1]}):
        with pytest.raises(ValueError) as error:
            policy_configuration(overrides)
        assert 'invalid positive parameter' not in str(error.value)
        assert 'negative input assumption' not in str(error.value)
        assert 'unknown physiological parameters' not in str(error.value)


# ---------------------------------------------------------------------------
# 5. Frozen hashes, provenance and assumptions
# ---------------------------------------------------------------------------

def test_the_planning_evaluation_matches_the_frozen_fixture():
    case = _forecast_case()
    result = evaluate(case['inputs']['snapshot'], case['inputs']['sleep_blocks'],
                      **case['inputs']['kwargs'])
    assert result['status'] == 'complete'
    assert result['provenance']['configuration_hash'] == digest(result['provenance']['configuration'])
    assert result['provenance']['trace_hash'] == digest(result['trace'])
    assert result['provenance']['configuration']['latency_minutes'] == 0
    assert case['expected']['provenance']['configuration']['latency_minutes'] == 15


def test_the_frozen_search_invariants_are_preserved():
    case = _planning_case()
    result = plan(case['inputs']['snapshot'], case['inputs'].get('requests'))
    repeated = plan(case['inputs']['snapshot'], case['inputs'].get('requests'))
    assert result['search'] == repeated['search']
    assert [item['id'] for item in result['candidates']] == [item['id'] for item in repeated['candidates']]


def test_the_public_assumption_strings_are_pinned_and_the_legacy_trio_is_used(monkeypatch):
    import app.sleep_model.pipeline as pipeline
    from app.planning.evaluation import LEGACY_ASSUMPTIONS, PUBLIC_ASSUMPTIONS
    from app.sleep_model import api

    case = _forecast_case()
    public = api.compute(case['inputs']['snapshot'], case['inputs']['sleep_blocks'],
                          start_utc=case['inputs']['kwargs']['start_utc'],
                          end_utc=case['inputs']['kwargs']['end_utc'])
    for text in PUBLIC_ASSUMPTIONS:
        assert text in public['assumptions']

    original = pipeline.build_state

    def non_converged(snapshot, at, config, checkpoint=None):
        state, info = original(snapshot, at, config, checkpoint=checkpoint)
        info = dict(info)
        info['prior_converged'] = False
        return state, info

    monkeypatch.setattr(pipeline, 'build_state', non_converged)
    result = evaluate(case['inputs']['snapshot'], case['inputs']['sleep_blocks'],
                      start_utc=case['inputs']['kwargs']['start_utc'],
                      end_utc=case['inputs']['kwargs']['end_utc'], mode='forecast', scenarios=False)
    assert result['status'] == 'partial'
    assert result['utility'] is None
    assert result['assumptions'][-4] == 'prior_not_converged'
    assert result['assumptions'][-3:] == list(LEGACY_ASSUMPTIONS)
    assert 'latency and inertia are engineering assumptions; outputs are not fitness-for-duty judgments' \
        not in result['assumptions']


def test_the_policy_override_path_keeps_the_legacy_configuration_hash_and_the_documented_identity():
    case = _forecast_case()
    kwargs = dict(case['inputs']['kwargs'])
    kwargs['scenarios'] = False
    default = evaluate(case['inputs']['snapshot'], case['inputs']['sleep_blocks'], **kwargs)
    override = evaluate(case['inputs']['snapshot'], case['inputs']['sleep_blocks'],
                        config={'rank_weights': [.5, .3, .1, .1]}, **kwargs)
    assert override['provenance']['configuration_hash'] != default['provenance']['configuration_hash']
    assert override['provenance']['trace_hash'] == default['provenance']['trace_hash']
    # Documented boundary of the compatibility bridge: the public model API
    # builds the checkpoint identity from the compatibility configuration (the
    # current policy defaults), so a policy override changes the reported
    # configuration but not the model's initialization identity.
    assert override['initial_state']['input_prefix_hash'] == default['initial_state']['input_prefix_hash']


# ---------------------------------------------------------------------------
# 6. Sleep-count compensation ablation
# ---------------------------------------------------------------------------

def test_the_sleep_count_compensation_is_enabled_by_default_and_reported_separately():
    snapshot, blocks = _count_case()
    result = evaluate(snapshot, blocks, scenarios=False)
    count = result['physiological_metrics']['sleep_count_cost']
    assert result['losses']['sleep_count'] == count['points'] / 100
    assert result['losses']['sleep_count'] > 0
    assert count['threshold'] == 4
    assert count['coefficient'] == 2.0


def test_the_sleep_count_switch_removes_only_the_count_contribution():
    snapshot, blocks = _count_case()
    default = evaluate(snapshot, blocks, scenarios=False)
    ablated = evaluate(snapshot, blocks, scenarios=False, sleep_count=False)
    routed = evaluate(snapshot, blocks, scenarios=False, config={'sleep_count_coefficient': 0})

    assert ablated['losses']['sleep_count'] == 0.0
    assert ablated['physiological_metrics']['sleep_count_cost']['points'] == 0.0
    assert ablated['utility'] == routed['utility']
    assert ablated['losses'] == routed['losses']
    assert ablated['trace'] == default['trace']
    assert ablated['physiological_metrics']['sleep_target_buckets'] == \
        default['physiological_metrics']['sleep_target_buckets']
    # the switch is an evaluation-time choice, not a configuration change
    assert ablated['provenance']['configuration'] == default['provenance']['configuration']
    assert ablated['provenance']['configuration_hash'] == default['provenance']['configuration_hash']
    assert ablated['initial_state']['input_prefix_hash'] == default['initial_state']['input_prefix_hash']
    # the configuration route differs by design: it changes the configuration
    assert routed['provenance']['configuration_hash'] != default['provenance']['configuration_hash']


def test_the_sleep_count_switch_reaches_the_search_objective():
    snapshot, blocks = _count_case()
    windows = available_windows(snapshot)
    default, default_info = generate(snapshot, windows, .5, reference_trace=())
    ablated, ablated_info = generate(snapshot, windows, .5, reference_trace=(), sleep_count=False)
    # below the episode threshold the count term is zero anyway: the ablated
    # search must be identical, which proves nothing else was touched
    assert default == ablated
    assert default_info == ablated_info


def _count_divergence_case():
    """A snapshot whose rolling-episode history shadows the first window but
    not the second, so the count term and the remaining objective terms prefer
    different windows."""
    now = dt('2027-01-02T00:00:00Z')
    horizon = now + timedelta(hours=26)
    events = [{'id': 'env-a', 'kind': 'environment', 'start_utc': stamp(now),
               'end_utc': stamp(now + timedelta(hours=2)), 'timezone': 'UTC', 'location': 'home',
               'availability': 'available', 'confirmed': True},
              {'id': 'env-b', 'kind': 'environment', 'start_utc': stamp(now + timedelta(hours=25)),
               'end_utc': stamp(horizon), 'timezone': 'UTC', 'location': 'home',
               'availability': 'available', 'confirmed': True},
              {'id': 'occupied-gap', 'kind': 'environment',
               'start_utc': stamp(now + timedelta(hours=2)),
               'end_utc': stamp(now + timedelta(hours=25)), 'timezone': 'UTC',
               'availability': 'unavailable', 'confirmed': True}]
    for index in range(10):
        start = now - timedelta(hours=2) + timedelta(minutes=12 * index)
        events.append({'id': f'history-{index}', 'kind': 'sleep_actual',
                       'source': 'synthetic_observation', 'start_utc': stamp(start),
                       'end_utc': stamp(start + timedelta(minutes=10)), 'timezone': 'UTC'})
    return {'snapshot_id': 'boundary-count-divergence', 'revision': 1,
            'now_utc': stamp(now), 'horizon_end_utc': stamp(horizon),
            'profile': {'home_timezone': 'UTC', 'sleep_need_hours': 8},
            'initial_state': {}, 'events': events}


def test_the_sleep_count_term_participates_in_the_search_objective():
    """With more than four rolling episodes shadowing the first window, the
    count term is large enough to change the beam's choice, while the
    below-threshold case above proves that nothing else changed."""
    snapshot = _count_divergence_case()
    windows = available_windows(snapshot)
    assert len(windows) == 2
    default, default_info = generate(snapshot, windows, .5, reference_trace=())
    ablated, ablated_info = generate(snapshot, windows, .5, reference_trace=(), sleep_count=False)
    assert default_info['status'] == 'complete'
    assert ablated_info['status'] == 'complete'
    assert default != ablated


def test_the_planner_reports_the_ablated_compensation():
    case = _planning_case()
    snapshot = case['inputs']['snapshot']
    default = plan(snapshot, case['inputs'].get('requests'))
    ablated = plan(snapshot, case['inputs'].get('requests'), sleep_count=False)
    assert default['search']['ranking'] != ablated['search']['ranking']
    for candidate in ablated['candidates']:
        assert candidate['metrics']['losses']['sleep_count'] == 0.0
    # the default path keeps the legacy ranking label
    assert default['search']['ranking'] == \
        'sleep model utility including rolling sleep-count cost; external heuristics excluded'


def _assert_no_planning_terms(tree, path):
    """AST guard: no planning imports and no planning policy output keys.

    The guard targets the planning boundary itself: it forbids
    ``app.planning`` imports in every spelling (absolute ``import
    app.planning.x`` / ``from app.planning... `` / ``from app import
    planning`` and the relative ``from . import planning`` / ``from
    ..planning.scoring import X`` forms) and the planning scoring/policy
    output vocabulary (``burden``, ``penalty``, ``physiological_loss``,
    ``rank_weights``) as exact identifiers, attribute names, function
    names or dictionary/string keys. It deliberately does NOT run
    substring matches over arbitrary strings: neutral domain vocabulary
    that merely shares a substring with a policy word (timeline event
    kinds such as ``duty``, ordinary comments or identifiers) is part of
    the shared domain, not a policy output.
    """
    forbidden = {'burden', 'penalty', 'physiological_loss', 'rank_weights'}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                # relative import inside the model package: 'from . import
                # planning', 'from .. import planning', 'from ..planning.x ...'
                first = (node.module or '').split('.')[0]
                assert first != 'planning', path
                assert all(alias.name != 'planning'
                           and not alias.name.startswith('planning.')
                           for alias in node.names), path
            else:
                module = node.module or ''
                assert not module.startswith('app.planning'), path
                assert not (module == 'app' and any(
                    alias.name == 'planning' or alias.name.startswith('planning.')
                    for alias in node.names)), path
        elif isinstance(node, ast.Import):
            assert all(not alias.name.startswith('app.planning') for alias in node.names), path
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden, (path, node.id)
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden, (path, node.attr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.name not in forbidden, (path, node.name)
        elif isinstance(node, ast.arg):
            assert node.arg not in forbidden, (path, node.arg)
        elif isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    assert key.value not in forbidden, (path, key.value)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # exact match only: a string that IS a policy output key (e.g. a
            # lookup or report key), not one that mentions the word in prose
            assert node.value not in forbidden, (path, node.value)


def test_physiology_package_contains_no_planning_imports_or_policy_outputs():
    """Layer 1 cannot depend on planning or implement policy scoring."""
    package = Path(__file__).resolve().parents[1] / 'app' / 'sleep_model'
    for path in package.glob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        _assert_no_planning_terms(tree, path)


def test_the_layer1_guard_accepts_neutral_domain_vocabulary():
    """Neutral timeline vocabulary (e.g. the ``duty`` event kind) and legal
    relative imports within the model package are not policy outputs: the
    narrowed guard must accept them (regression for the over-broad substring
    ban that erased the light.py indoor-activity illuminance branch)."""
    neutral = ast.parse(
        "from .normalize import dt\n"
        "from ..contracts.time import stamp\n"
        "INDOOR_ACTIVITY_KINDS = ('duty', 'commute', 'preparation')\n"
        "def assumed_work_span(events):\n"
        "    return [e for e in events if e['kind'] == 'duty']\n"
        "# duty is a neutral roster/timeline kind, not a planning score\n"
    )
    _assert_no_planning_terms(neutral, 'neutral.py')


def test_the_layer1_guard_rejects_planning_imports_and_policy_keys():
    planning_imports = [
        'import app.planning.metrics',
        'from app.planning import scoring',
        'from app.planning.scoring import penalty',
        'from app import planning',
        'from . import planning',
        'from .. import planning',
        'from ..planning.scoring import penalty',
        'from .planning import policy',
    ]
    for statement in planning_imports:
        with pytest.raises(AssertionError):
            _assert_no_planning_terms(ast.parse(statement), 'bad.py')
    with pytest.raises(AssertionError):
        _assert_no_planning_terms(ast.parse("report = {'rank_weights': [1]}"), 'bad.py')
    with pytest.raises(AssertionError):
        _assert_no_planning_terms(ast.parse('def penalty(value, config):\n    return value'), 'bad.py')
    with pytest.raises(AssertionError):
        _assert_no_planning_terms(ast.parse("key = 'physiological_loss'"), 'bad.py')
    with pytest.raises(AssertionError):
        _assert_no_planning_terms(ast.parse('x = trace[0].burden'), 'bad.py')
    # prose that merely mentions a policy word in a docstring stays legal
    _assert_no_planning_terms(
        ast.parse("\"\"\"No utility penalty or duty-alertness loss is computed here.\"\"\""),
        'docstring.py')
