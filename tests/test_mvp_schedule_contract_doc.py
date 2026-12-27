"""Rule-tier OpenAPI anti-drift guard for the code-verified MVP schedule contract.

The contract document's machine-checked route index must never drift from the
live FastAPI application. No database, ODE solver, network, or LLM is used.
"""
from __future__ import annotations

from pathlib import Path
import re
import warnings

from app.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_DOC = REPO_ROOT / "docs" / "api" / "mvp-schedule-contract.md"
README = REPO_ROOT / "README.md"

_INDEX_START = "<!-- mvp-route-index:start -->"
_INDEX_END = "<!-- mvp-route-index:end -->"
_ROUTE_ROW_RE = re.compile(
    r"^\|\s*`?(GET|POST|PATCH|DELETE)`?\s*\|\s*`?(/[^`|\s]+)`?\s*\|",
    re.MULTILINE,
)


def _documented_routes(text: str) -> set[tuple[str, str]]:
    assert _INDEX_START in text
    assert _INDEX_END in text
    block = text.split(_INDEX_START, 1)[1].split(_INDEX_END, 1)[0]
    return set(_ROUTE_ROW_RE.findall(block))


def test_mvp_schedule_contract_doc_routes_exist_in_openapi():
    routes = _documented_routes(CONTRACT_DOC.read_text(encoding="utf-8"))
    assert len(routes) >= 40, f"parsed only {len(routes)} documented routes"
    for required in (
        ("POST", "/api/v1/schedule/propose"),
        ("POST", "/api/v1/schedule/replan"),
        ("PATCH", "/api/v1/commitments/{commitment_id}"),
        ("POST", "/api/v1/commitments/{commitment_id}/lock"),
        ("POST", "/api/v1/commitments/{commitment_id}/unlock"),
        ("DELETE", "/api/v1/commitments/{commitment_id}"),
        ("POST", "/api/v1/sleep/blocks/{block_id}/lock"),
        ("POST", "/api/v1/sleep/blocks/{block_id}/unlock"),
        ("DELETE", "/api/v1/sleep/blocks/{block_id}"),
        ("GET", "/api/v1/schedule/state"),
    ):
        assert required in routes, f"contract route index missing {required}"

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Duplicate Operation ID", category=UserWarning
        )
        paths = create_app().openapi()["paths"]
    missing = [
        f"{method} {path}"
        for method, path in sorted(routes)
        if path not in paths or method.lower() not in paths[path]
    ]
    assert not missing, (
        "documented MVP routes missing from app.openapi()['paths']: "
        + ", ".join(missing)
    )
    assert "docs/api/mvp-schedule-contract.md" in README.read_text(encoding="utf-8")
