"""Shared test helpers: standardized test doubles and fixture loaders.

Contents:

- ``fake_physics``: deterministic ms-level Layer 1/2 stand-ins for the
  ablation harness (``fast_ablation`` fixture) with real geometric
  ``duty_overlap`` gate semantics and a fail-fast ODE solver guard;
- ``stub_reactive_compute``: replaces only the reactive-review ODE entry
  point, keeping the real rule engines running;
- ``scenario_fixtures``: loader for the canonical mini scenario fixtures
  under ``tests/fixtures/scenarios/``.
"""
