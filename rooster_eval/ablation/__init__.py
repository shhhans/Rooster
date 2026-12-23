"""``rooster_eval`` offline ablation harness (Route 2 Slice 2A, Issue #23).

A pluggable three-arm offline ablation over Eva's real frozen-roster 120 h
windows:

- versioned, read-only JSON scenario fixtures extracted from the static
  backup ``.timeline_kens/evaluation-initial-2026-11.db`` (SHA256-pinned);
- a ``PlannerArm`` protocol + registry with ``instinctive``, ``vanilla_llm``
  and ``rooster_full`` (deterministic Layer 3 ``app.planner`` ``balanced``
  policy, zero LLM calls);
- a deterministic Mock/Dry-Run mode and a live MiniMax runner CLI writing
  full JSONL traces;
- six evaluation/report views (3 primary + 3 robustness/diagnostic).

The harness never mutates Layer 1 equations or Layer 2 gate rules and never
touches the legacy ``app.planning`` scoring paths.
"""
from .version import HARNESS_VERSION
from .extractor import (DEFAULT_ANCHORS, DEFAULT_SOURCE_SHA256, SCENARIO_SCHEMA_VERSION,
                        canonical_bytes, extract_fixtures, fixture_fingerprint)
from .fixtures import (DEFAULT_FIXTURE_DIR, FixtureError, Scenario, load_scenario,
                       load_scenarios, validate_scenario)
from .arms import (ArmRegistry, ArmRequest, ArmRunResult, InstinctiveArm, PlannerArm,
                   RoosterFullArm, ToolSeam, VanillaLLMArm, default_registry,
                   parse_blocks_payload, register_arm_in, round_attempts)
from .runner import RunConfig, read_trace_lines, run_ablation, write_outputs
from .panel_export import (GRID_HORIZON_HOURS, GRID_STEP_HOURS, GRID_TAIL_HOURS,
                           PANEL_SCHEMA_VERSION, PanelExportError, export_panel_data,
                           write_panel_data)

__all__ = [
    'HARNESS_VERSION',
    # extractor / fixtures
    'SCENARIO_SCHEMA_VERSION', 'DEFAULT_SOURCE_SHA256', 'DEFAULT_ANCHORS',
    'extract_fixtures', 'fixture_fingerprint', 'canonical_bytes',
    'DEFAULT_FIXTURE_DIR', 'FixtureError', 'Scenario', 'load_scenario',
    'load_scenarios', 'validate_scenario',
    # arms
    'PlannerArm', 'ArmRegistry', 'ArmRequest', 'ArmRunResult', 'ToolSeam',
    'InstinctiveArm', 'VanillaLLMArm', 'RoosterFullArm', 'default_registry',
    'parse_blocks_payload', 'register_arm_in', 'round_attempts',
    # runner
    'RunConfig', 'run_ablation', 'write_outputs', 'read_trace_lines',
    # rooster-panel-v1 exporter (Issue #31, ADR-0004)
    'PANEL_SCHEMA_VERSION', 'GRID_STEP_HOURS', 'GRID_HORIZON_HOURS', 'GRID_TAIL_HOURS',
    'PanelExportError', 'export_panel_data', 'write_panel_data',
]
