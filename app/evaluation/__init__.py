"""Layer 2 core evaluator (Route 2, ADR-0002).

Decoupled outcome-metrics facade atop the locked Layer 1 physiology kernel:
a Strict Validity Gate with per-block diagnostics, the causal 24 h
slow-debt recovery curve with its ReserveScore display mapping, the
internal-phase circadian alignment (CPD), and the off-duty waking quality
with its ``W_eff`` display wrapper -- plus the pairwise
``compare_sleep_plans`` seam. Zero blast radius into the legacy
``app.planning`` scoring paths, with an Instinctive Sleeper and an optional
realized-sleep sensitivity view.
"""
from app.sleep_model.literature import D0

from .constants import (D_4H, DUTY_EVENT_KINDS, EQ17_ROUNDING_TOLERANCE_HOURS,
                        EQ18_MIN_PLAN_HOURS, EQ18_SOL_MINUTES, GRID_STEP_HOURS,
                        INERTIA_BUFFER_HOURS, NAP_MAX_HOURS, PVT_IMPAIRMENT_RT_MS,
                        RT_RESTED_MS, SOL_HARD_GATE_MINUTES, SOL_OPTIMAL_BAND_MINUTES,
                        SLEEP_EFFICIENCY_MIN, W_LOCAL_DAY_END_HOUR,
                        W_LOCAL_DAY_START_HOUR, WARMUP_REQUIREMENT_HOURS)
from .report import (BlockDiagnostics, CircadianAlignment, CircadianDayDeviation,
                     GateFailure, PlanComparison, RealizedBlock, RealizedSensitivity,
                     RecoveryCurve, SleepPlanReport, ValidityGate, WakingQuality,
                     WakingQualitySample)
from .facade import EVALUATOR_API_VERSION, compare_sleep_plans, evaluate_sleep_plan
from .instinctive import FailureKind, InstinctiveScheduleResult, simulate_instinctive_schedule

__all__ = [
    'EVALUATOR_API_VERSION',
    # public facade
    'evaluate_sleep_plan', 'compare_sleep_plans', 'simulate_instinctive_schedule',
    'InstinctiveScheduleResult', 'FailureKind',
    # report structures
    'SleepPlanReport', 'PlanComparison', 'ValidityGate', 'GateFailure',
    'BlockDiagnostics', 'RealizedBlock', 'RealizedSensitivity',
    'RecoveryCurve', 'CircadianAlignment', 'CircadianDayDeviation',
    'WakingQuality', 'WakingQualitySample',
    # auditable constants (ADR-0002: primary-source vs display engineering)
    'PVT_IMPAIRMENT_RT_MS', 'SOL_HARD_GATE_MINUTES', 'SOL_OPTIMAL_BAND_MINUTES',
    'EQ17_ROUNDING_TOLERANCE_HOURS', 'EQ18_SOL_MINUTES', 'EQ18_MIN_PLAN_HOURS',
    'SLEEP_EFFICIENCY_MIN', 'NAP_MAX_HOURS', 'INERTIA_BUFFER_HOURS',
    'D0', 'D_4H', 'RT_RESTED_MS',
    'GRID_STEP_HOURS', 'WARMUP_REQUIREMENT_HOURS', 'W_LOCAL_DAY_START_HOUR',
    'W_LOCAL_DAY_END_HOUR', 'DUTY_EVENT_KINDS',
]
