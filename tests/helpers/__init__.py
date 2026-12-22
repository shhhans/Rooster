"""Shared test helpers: standardized test doubles and fixture loaders.

Contents:

- ``fake_physics``: deterministic ms-level Layer 1/2 stand-ins for the
  ablation harness (``fast_ablation`` fixture) with real geometric
  ``duty_overlap`` gate semantics and a fail-fast ODE solver guard;
- ``scenario_fixtures``: loader for the canonical mini scenario fixtures
  under ``tests/fixtures/scenarios/``.
"""
