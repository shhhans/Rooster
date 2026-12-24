"""Serializable report structures of the Layer 2 core evaluator.

The facade returns frozen dataclasses so downstream consumers (planning,
``rooster_eval``) receive a stable, typed surface; ``to_dict`` renders the
JSON-serializable form. Fields are additive-only by convention: later slices
(Ticket B's realized-sleep sensitivity view) extend these classes with
optional fields carrying defaults, never by reshaping existing ones.
"""
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class GateFailure:
    """One structured validity-gate failure reason."""

    code: str
    block_id: Optional[str]
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidityGate:
    """Strict validity gate: overall verdict, per-criterion flags, reasons.

    ``criteria`` booleans (all must hold for ``passed``):

    - ``hard_constraints``: zero overlap between candidate sleep blocks and
      work-adjacent non-sleepable spans (Duty / flight / commute) plus fixed
      Commitments (block-block overlap is rejected as input);
    - ``sol_hard_gate``: every block's predicted SOL <= 30 min (Ohayon 2017);
    - ``sol_eq18_min_duration``: zsab144 Eq 18 (SOL >= 15 min requires
      planned >= 1.0 h);
    - ``main_sleep_eq17_spontaneous``: every Sleep Block satisfies zsab144
      Eq 17 (planned <= spontaneous duration plus one minute rounding
      tolerance); the legacy criterion key is retained for schema stability;
    - ``main_sleep_sleep_efficiency`` / ``nap_inertia_buffer``: retained as
      always-true diagnostic compatibility keys (single-track gate no longer
      rejects on SE >= 85% or a 15 min post-wake sleep buffer).
    """

    passed: bool
    criteria: Dict[str, bool]
    failure_reasons: List[GateFailure] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {'passed': self.passed, 'criteria': dict(self.criteria),
                'failure_reasons': [reason.to_dict() for reason in self.failure_reasons]}


@dataclass(frozen=True)
class BlockDiagnostics:
    """Per-block physiological diagnostics for a closed repair loop.

    ``track`` is duration-based diagnostics only: ``strategic_nap`` for
    planned windows of at most 40 min (NASA controlled rest), ``main_sleep``
    otherwise. ``cliff_margin`` remains ``None`` on the short-nap diagnostic
    side. ``sleep_efficiency`` deducts SOL at most once:
    ``realized_sleep_hours == max(0, min(planned - SOL, spontaneous))``, and
    both ``sleep_efficiency`` and ``inertia_buffer_ok`` are pure diagnostic
    fields, never single-track gate failures.
    """

    block_id: str
    start_utc: str
    end_utc: str
    track: str
    planned_hours: float
    sol_minutes: float
    sol_optimal: bool
    spontaneous_duration_hours: Optional[float]
    realized_sleep_hours: float
    sleep_efficiency: float
    unfilled_plan_hours: float
    truncation_deficit_hours: Optional[float]
    cliff_margin_hours: Optional[float]
    inertia_buffer_ok: bool
    passed: bool
    failure_reasons: List[GateFailure] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result['failure_reasons'] = [reason.to_dict() for reason in self.failure_reasons]
        return result


@dataclass(frozen=True)
class RecoveryCurve:
    """Causal 24 h slow-debt deviation curve on a 15 min grid.

    ``d_bar`` is ``mean(d over [t-24h, t]) - habitual cycle mean`` integrated exactly per
    segment from the UMP kernel's analytic evolution (no Riemann sum). The
    grid spans ``[t0 - 48h, t0 + horizon]`` so the history and the forked
    forward proposals meet at t0 with zero jump. ``reserve_score`` is the
    display mapping ``100 * exp(-max(0, d_bar) / D_4h)``.
    """

    grid_start_utc: str
    grid_end_utc: str
    step_hours: float
    times_utc: List[str]
    d_bar: List[float]
    reserve_score: List[float]
    d_bar_end: float
    d_instant_end: float
    d0: float
    d_4h: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CircadianDayDeviation:
    """Fischer et al. (2016) internal-phase CPD components for one internal day."""

    day_index: int
    start_utc: str
    end_utc: str
    x_hours: float
    y_hours: float
    cpd_hours: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CircadianAlignment:
    """Internal-phase circadian alignment over the horizon.

    Computed directly on Layer 1's circadian phase shift ``delta_phi(t)``
    (Fischer et al. 2016 Composite Phase Deviation): ``x`` is the daily
    displacement of the internal phase from its entrained reference, ``y``
    the day-to-day phase jump. Internal 24 h days are anchored at the
    reference time, so no wall-clock timezone-switch artifact can appear
    and no small-denominator blowup is possible.
    """

    days: List[CircadianDayDeviation]
    mean_cpd_hours: float
    max_cpd_hours: float

    def to_dict(self) -> Dict[str, Any]:
        return {'days': [day.to_dict() for day in self.days],
                'mean_cpd_hours': self.mean_cpd_hours,
                'max_cpd_hours': self.max_cpd_hours}


@dataclass(frozen=True)
class WakingQualitySample:
    """One piecewise-constant RT sample of the non-duty awake set (diagnostic)."""

    start_utc: str
    end_utc: str
    rt_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WakingQuality:
    """Off-duty waking quality over the non-duty awake set M of [t0, t0+H).

    Raw primary-source metrics (1-4) plus the display wrapper ``w_eff``:

    1. ``non_duty_awake_hours`` (h);
    2. supra-340 ms (0.06% BAC) exceedance duration (h) and supra-threshold
       AUC (ms*h) of ``max(0, RT(t) - 340)`` over M;
    3. ``pvt_mean_rt_ms`` / ``pvt_p95_rt_ms`` / ``pvt_max_rt_ms`` and the
       Basner & Dinges (2011) response speed ``mean_reciprocal_rt_per_s``
       (duration-weighted mean of 1000/RT over M, a continuous-time adaptation);
    4. life compatibility: planned sleep overlap with flexible Commitments, Habit deviation and
       local daytime coverage of the pre-fixed local activity window.

    ``w_eff`` integrates the pre-fixed local daytime kernel ``w_local``
    times ``clip((340 - RT) / (340 - RT_rested), 0, 1)`` over M (weighted
    effective waking hours; never body CBT). ``awake_rt_samples`` carries
    the piecewise-constant RT sampling used by ``compare_sleep_plans``.
    """

    non_duty_awake_hours: float
    supra_exceedance_hours: float
    supra_auc_ms_hours: float
    pvt_mean_rt_ms: Optional[float]
    pvt_p95_rt_ms: Optional[float]
    pvt_max_rt_ms: Optional[float]
    mean_reciprocal_rt_per_s: Optional[float]
    flexible_commitment_overlap_hours: float
    habit_deviation_hours: float
    local_daytime_coverage_hours: float
    local_daytime_coverage_fraction: Optional[float]
    w_eff: float
    awake_rt_samples: List[WakingQualitySample] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result['awake_rt_samples'] = [sample.to_dict() for sample in self.awake_rt_samples]
        return result


@dataclass(frozen=True)
class RealizedBlock:
    """Planned opportunity and realized sleep; natural duration starts at realized onset."""
    block_id: str
    planned_hours: float
    sol_minutes: float
    spontaneous_duration_hours: Optional[float]
    realized_sleep_hours: float
    unachieved_hours: float
    realized_start_utc: Optional[str]
    realized_end_utc: Optional[str]


@dataclass(frozen=True)
class RealizedSensitivity:
    """Separate sensitivity outputs propagated from realized sleep intervals."""
    per_block_diagnostics: List[RealizedBlock]
    recovery_curve: RecoveryCurve
    circadian_alignment: CircadianAlignment
    waking_quality: WakingQuality

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SleepPlanReport:
    """Full Layer 2 evaluation of one candidate sleep plan.

    ``timeline_identity`` pins the evaluated Timeline snapshot content so
    ``compare_sleep_plans`` can reject cross-timeline comparisons.
    """

    reference_time_utc: str
    horizon_hours: float
    horizon_end_utc: str
    timeline_identity: str
    validity_gate: ValidityGate
    per_block_diagnostics: List[BlockDiagnostics]
    recovery_curve: RecoveryCurve
    circadian_alignment: CircadianAlignment
    waking_quality: WakingQuality
    kernel: str
    api_version: str
    physiology_kernel: str
    realized_sensitivity: Optional[RealizedSensitivity] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            'reference_time_utc': self.reference_time_utc,
            'horizon_hours': self.horizon_hours,
            'horizon_end_utc': self.horizon_end_utc,
            'timeline_identity': self.timeline_identity,
            'validity_gate': self.validity_gate.to_dict(),
            'per_block_diagnostics': [block.to_dict() for block in self.per_block_diagnostics],
            'recovery_curve': self.recovery_curve.to_dict(),
            'circadian_alignment': self.circadian_alignment.to_dict(),
            'waking_quality': self.waking_quality.to_dict(),
            'kernel': self.kernel,
            'api_version': self.api_version,
            'physiology_kernel': self.physiology_kernel,
        }
        if self.realized_sensitivity is not None:
            result['realized_sensitivity'] = self.realized_sensitivity.to_dict()
        return result


@dataclass(frozen=True)
class PlanComparison:
    """Pairwise delta of two reports from the same reference time / Timeline.

    Every delta is ``candidate - baseline``. ``common_awake_delta_rt_ms`` is
    the mean RT difference over the common non-duty awake intersection; it
    is ``None`` when the intersection is empty.
    """

    delta_w_eff: float
    delta_d_bar_end: float
    delta_d_instant_end: float
    waking_quality_deltas: Dict[str, Optional[float]]
    common_awake_delta_rt_ms: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
