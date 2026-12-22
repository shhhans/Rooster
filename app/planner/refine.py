"""Stage 2: deterministic local boundary refinement on top terminal candidates."""
from dataclasses import dataclass
from datetime import timedelta
from typing import List, Sequence, Tuple

from .constants import (NAP_MAX_DURATION_MINUTES, NAP_MIN_DURATION_MINUTES,
                        REFINE_SHIFT_MINUTES, STRATEGIC_NAP_ROLE)
from .context import PhaseTrack, PlacedSleep, PlannerContext
from .search import BeamState, blocks_signature

PROXY_EPSILON = 1e-12
NAP_MIN_DURATION_HOURS = NAP_MIN_DURATION_MINUTES / 60.0
NAP_MAX_DURATION_HOURS = NAP_MAX_DURATION_MINUTES / 60.0


@dataclass(frozen=True)
class RefinementOutput:
    candidates: Tuple[Tuple[PlacedSleep, ...], ...]
    proposals: int
    accepted: int


def _overlaps_any(candidate: PlacedSleep, blocks: Sequence[PlacedSleep]) -> bool:
    return any(candidate.start < other.end and other.start < candidate.end
               for other in blocks)


def _strictly_improves(old: Tuple[float, ...], new: Tuple[float, ...]) -> bool:
    """Pareto improvement: no dimension regresses, at least one strictly rises."""
    return (all(n >= o - PROXY_EPSILON for o, n in zip(old, new))
            and any(n > o + PROXY_EPSILON for o, n in zip(old, new)))


def _propose_shifts(context: PlannerContext, blocks: Tuple[PlacedSleep, ...],
                    original_blocks: Tuple[PlacedSleep, ...], index: int,
                    phase_track: PhaseTrack,
                    window: Tuple, old_proxy: Tuple[float, ...]
                    ) -> Tuple[List[Tuple[PlacedSleep, ...]], int]:
    proposals = 0
    accepted: List[Tuple[PlacedSleep, ...]] = []
    block = blocks[index]
    reference_block = original_blocks[index]
    window_start, window_end = window
    prefix_blocks = original_blocks[:index]

    def candidate_bounds(delta):
        yield (block.start + delta, block.end)
        yield (block.start, block.end + delta)
        if block.role == STRATEGIC_NAP_ROLE:
            # Translate a nap as a whole so its 30-40 min duration stays
            # inside the Layer 2 controlled-rest band while its timing adapts.
            yield (block.start + delta, block.end + delta)

    for delta_minutes in REFINE_SHIFT_MINUTES:
        delta = timedelta(minutes=delta_minutes)
        for new_start, new_end in candidate_bounds(delta):
            if new_start < window_start or new_end > window_end:
                continue
            if new_start < context.reference_time or new_end > context.end_time:
                continue
            if new_end <= new_start:
                continue
            if block.role == STRATEGIC_NAP_ROLE:
                duration_hours = (new_end - new_start).total_seconds() / 3600.0
                if duration_hours < NAP_MIN_DURATION_HOURS - 1e-9:
                    continue
                if duration_hours > NAP_MAX_DURATION_HOURS + 1e-9:
                    continue
            # Cumulative boundary displacement stays within one ±30 min step of
            # the Stage 1 terminal block.
            if abs((new_start - reference_block.start).total_seconds()) > 30 * 60:
                continue
            if abs((new_end - reference_block.end).total_seconds()) > 30 * 60:
                continue
            shifted = PlacedSleep(start=new_start, end=new_end, role=block.role)
            others = blocks[:index] + blocks[index + 1:]
            if _overlaps_any(shifted, others):
                continue
            proposals += 1
            new_blocks = blocks[:index] + (shifted,) + blocks[index + 1:]
            new_proxy, _ = context.plan_proxy(new_blocks)
            if not _strictly_improves(old_proxy, new_proxy):
                continue
            # The moved block's onset phase is that of its unchanged prior
            # prefix; the cached track already reflects those real sleeps.
            if not context.block_is_feasible_after(prefix_blocks, shifted, phase_track):
                continue
            accepted.append(new_blocks)
    return accepted, proposals


def refine_candidates(context: PlannerContext, targets: Sequence[BeamState], *,
                      rounds: int) -> RefinementOutput:
    accepted_variants: List[Tuple[PlacedSleep, ...]] = []
    seen = set()
    total_proposals = 0
    total_accepted = 0
    for state in targets:
        original_blocks = tuple(sorted(state.blocks, key=lambda item: (item.start, item.end)))
        for index, block in enumerate(original_blocks):
            window = context.window_containing(block)
            if window is None:
                continue
            prefix_blocks = original_blocks[:index]
            phase_track = context.phase_track_for(prefix_blocks, window[1])
            frontier = [original_blocks]
            for _ in range(max(0, rounds)):
                next_frontier: List[Tuple[PlacedSleep, ...]] = []
                for variant in frontier:
                    old_proxy, _ = context.plan_proxy(variant)
                    proposed, count = _propose_shifts(
                        context, variant, original_blocks, index,
                        phase_track, window, old_proxy)
                    total_proposals += count
                    for candidate in proposed:
                        signature = blocks_signature(candidate)
                        if signature in seen:
                            continue
                        seen.add(signature)
                        total_accepted += 1
                        accepted_variants.append(candidate)
                        next_frontier.append(candidate)
                frontier = next_frontier
                if not frontier:
                    break
    return RefinementOutput(candidates=tuple(accepted_variants),
                            proposals=total_proposals,
                            accepted=total_accepted)
