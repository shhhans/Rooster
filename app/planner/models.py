"""Public result data structures of the Layer 3 deterministic planner."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PlannerMetrics:
    """The four legacy objective dimensions plus retained raw Layer 2 metrics.

    Legacy 4D (ADR-0005) objective directions: ``off_duty_waking_quality``
    (``W_eff``), ``reserve_score`` (endpoint **ReserveScore** of the causal
    **Slow-Debt Recovery Curve**) and ``habit_commitment_alignment`` (negative
    **Habit** deviation minus flexible **Commitment** overlap) are maximized;
    ``cpd_mean_hours`` (internal-phase **Composite Phase Deviation**) is
    minimized.

    Extended raw metrics keep the individual Layer 2 components available
    for the explicit 3D policy (``supra_exceedance_hours`` in hours of severe
    fatigue above 340 ms, endpoint ``reserve_score`` and ``W_eff``) without
    redefining any legacy field.
    """

    off_duty_waking_quality: float
    reserve_score: float
    cpd_mean_hours: float
    habit_commitment_alignment: float
    supra_exceedance_hours: float = 0.0
    habit_deviation_hours: float = 0.0
    flexible_commitment_overlap_hours: float = 0.0
    supra_auc_ms_hours: float = 0.0
    d_bar_end: float = 0.0
    non_duty_awake_hours: float = 0.0
    max_cpd_hours: float = 0.0
    cpd_x_hours: Tuple[float, ...] = ()
    cpd_y_hours: Tuple[float, ...] = ()
    cpd_day_values_hours: Tuple[float, ...] = ()

    @property
    def objective_vector(self) -> Tuple[float, float, float, float]:
        """Legacy four dimensions oriented so higher is better."""
        return (self.off_duty_waking_quality, self.reserve_score,
                -self.cpd_mean_hours, self.habit_commitment_alignment)

    # Readable aliases matching Layer 2 vocabulary.
    @property
    def waking_quality(self) -> float:
        return self.off_duty_waking_quality

    @property
    def slow_debt_recovery(self) -> float:
        return self.reserve_score

    @property
    def circadian_alignment(self) -> float:
        return -self.cpd_mean_hours

    @property
    def habit_alignment(self) -> float:
        return self.habit_commitment_alignment


@dataclass(frozen=True)
class PlannerCandidate:
    """One Pareto-frontier **Sleep Plan** with its authoritative Layer 2 report."""

    blocks: Tuple[Dict[str, Any], ...]
    report: Any
    metrics: PlannerMetrics
    normalized_metrics: Tuple[float, ...]
    utopia_distance: float
    source: str

    @property
    def objective_vector(self) -> Tuple[float, float, float, float]:
        return self.metrics.objective_vector

    @property
    def canonical_signature(self) -> Tuple[Tuple[str, str], ...]:
        return tuple((block['start_utc'], block['end_utc']) for block in self.blocks)


@dataclass(frozen=True)
class PlannerPolicyPicks:
    """Named policy points on the Pareto frontier.

    Legacy 4D picks (``waking_first`` / ``recovery_first`` / ``habit_aligned``)
    are populated only under the legacy policy. The explicit 3D policy
    populates the three deterministic lifestyle picks (``more_daytime`` /
    ``less_fatigue`` / ``reserve_first``) alongside its own ``balanced`` knee.
    """

    balanced: Optional[PlannerCandidate]
    waking_first: Optional[PlannerCandidate]
    recovery_first: Optional[PlannerCandidate]
    habit_aligned: Optional[PlannerCandidate]
    more_daytime: Optional[PlannerCandidate] = None
    less_fatigue: Optional[PlannerCandidate] = None
    reserve_first: Optional[PlannerCandidate] = None


@dataclass(frozen=True)
class PlannerStats:
    """Deterministic solver statistics and metadata (no wall-clock fields)."""

    free_window_count: int
    stage1_expanded_count: int
    stage1_terminal_count: int
    refinement_proposals: int
    refinement_accepted: int
    refined_candidate_count: int
    deduplicated_candidates: int
    evaluated_candidates: int
    stage3_truncated_count: int
    invalid_candidates: int
    valid_candidates: int
    frontier_size: int
    beam_width: int
    scan_step_minutes: float
    refine_top_k: int
    refine_rounds: int
    max_evaluated_candidates: int


@dataclass(frozen=True)
class PlannerResult:
    """Structured result of :func:`app.planner.plan_sleep_schedules`."""

    reference_time_utc: str
    horizon_hours: float
    candidates: Tuple[PlannerCandidate, ...]
    balanced: Optional[PlannerCandidate]
    waking_first: Optional[PlannerCandidate]
    recovery_first: Optional[PlannerCandidate]
    habit_aligned: Optional[PlannerCandidate]
    stats: PlannerStats
    metadata: Dict[str, Any] = field(default_factory=dict)
    more_daytime: Optional[PlannerCandidate] = None
    less_fatigue: Optional[PlannerCandidate] = None
    reserve_first: Optional[PlannerCandidate] = None
    #: Optional experimental ordered-tolerance picks on the explicit 3D frontier.
    tolerance_picks: Dict[str, Optional[PlannerCandidate]] = field(default_factory=dict)

    @property
    def frontier(self) -> Tuple[PlannerCandidate, ...]:
        return self.candidates

    @property
    def policy_picks(self) -> PlannerPolicyPicks:
        return PlannerPolicyPicks(
            balanced=self.balanced,
            waking_first=self.waking_first,
            recovery_first=self.recovery_first,
            habit_aligned=self.habit_aligned,
            more_daytime=self.more_daytime,
            less_fatigue=self.less_fatigue,
            reserve_first=self.reserve_first,
        )

    @property
    def candidates_list(self) -> List[PlannerCandidate]:
        return list(self.candidates)
