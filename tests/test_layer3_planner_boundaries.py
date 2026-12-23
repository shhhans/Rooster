"""Static dependency-boundary guard for the greenfield Layer 3 planner."""
import ast
from pathlib import Path

PLANNER_DIR = Path(__file__).resolve().parents[1] / 'app' / 'planner'
FORBIDDEN_MODULE = 'app.planning'
FORBIDDEN_SYMBOL = 'simulate_instinctive_schedule'
# Layer 1/2 public roots plus the Lead-managed neutral shared time contract
# (``app.contracts``, re-exported by ``app.sleep_model.normalize``).
ALLOWED_PUBLIC_ROOTS = {'app.sleep_model', 'app.evaluation', 'app.contracts'}


def _planner_sources():
    files = sorted(PLANNER_DIR.rglob('*.py'))
    assert files, 'app/planner source files must exist'
    return files


def _forbidden_references(tree):
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == FORBIDDEN_MODULE or alias.name.startswith(FORBIDDEN_MODULE + '.'):
                    hits.append(('import', alias.name))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ''
            if module == FORBIDDEN_MODULE or module.startswith(FORBIDDEN_MODULE + '.'):
                hits.append(('from', module))
            for alias in node.names:
                if alias.name == FORBIDDEN_SYMBOL:
                    hits.append(('from-name', module, alias.name))
        elif isinstance(node, ast.Name):
            if node.id == FORBIDDEN_SYMBOL:
                hits.append(('name', node.id))
        elif isinstance(node, ast.Attribute):
            if node.attr == FORBIDDEN_SYMBOL:
                hits.append(('attribute', node.attr))
    return hits


def test_planner_has_zero_legacy_or_instinctive_baseline_references():
    for path in _planner_sources():
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(path))
        hits = _forbidden_references(tree)
        assert hits == [], f'{path.name} has forbidden references: {hits}'
        # No textual fallback either: the forbidden identifiers never appear.
        assert FORBIDDEN_MODULE not in source
        assert FORBIDDEN_SYMBOL not in source


def test_planner_imports_only_public_layer1_and_layer2_roots():
    for path in _planner_sources():
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            for module in modules:
                if module.startswith('app.'):
                    assert any(module == root or module.startswith(root + '.')
                               for root in ALLOWED_PUBLIC_ROOTS), (
                        f'{path.name} imports disallowed app module {module}')
