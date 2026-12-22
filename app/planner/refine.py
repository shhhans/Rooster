"""Stage 2: deterministic local boundary refinement on top terminal candidates."""
from dataclasses import dataclass
from datetime import timedelta
from typing import List, Sequence, Tuple

from .constants import REFINE_SHIFT_MINUTES
from .context import PlacedSleep, PlannerContext
from .search import BeamState, blocks_signature

PROXY_EPSILON = 1e-12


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
                    original_blocks: Tuple[PlacedSleep, ...],
                    old_proxy: Tuple[float, ...]) -> Tuple[List[Tuple[PlacedSleep, ...]], int]:
    proposals = 0
    accepted: List[Tuple[PlacedSleep, ...]] = []
    for index, block in enumerate(blocks):
        window = context.window_containing(block)
        if window is None:
            continue
        # Refinement preserves chronological ordering, so the original terminal
        # block at this index bounds the cumulative coordinate displacement.
        reference_block = original_blocks[index]
        window_start, window_end = window
        for delta_minutes in REFINE_SHIFT_MINUTES:
            delta = timedelta(minutes=delta_minutes)
            for boundary in ('start', 'end'):
                new_start = block.start + delta if boundary == 'start' else block.start
                new_end = block.end + delta if boundary == 'end' else block.end
                if new_start < window_start or new_end > window_end:
                    continue
                if new_start < context.reference_time or new_end > context.end_time:
                    continue
                if new_end <= new_start:
                    continue
                # Stay within one local coordinate step of the Stage 1 terminal.
                if abs((new_start - reference_block.start).total_seconds()) > 30 * 60:
                    continue
                if abs((new_end - reference_block.end).total_seconds()) > 30 * 60:
                    continue
                shifted = PlacedSleep(start=new_start, end=new_end, role=block.role)
                others = blocks[:index] + blocks[index + 1:]
                if _overlaps_any(shifted, others):
                    continue
                proposals += 1
                new_blocks = tuple(sorted(blocks[:index] + (shifted,) + blocks[index + 1:],
                                          key=lambda item: item.start))
                if not context.plan_is_feasible(new_blocks):
                    continue
                new_proxy, _ = context.plan_proxy(new_blocks)
                if _strictly_improves(old_proxy, new_proxy):
                    accepted.append(new_blocks)
    return accepted, proposals


def refine_candidates(context: PlannerContext, targets: Sequence[BeamState], *,
                      rounds: int) -> RefinementOutput:
    all_candidates: List[Tuple[PlacedSleep, ...]] = []
    seen = set()
    total_proposals = 0
    total_accepted = 0
    for state in targets:
        original_blocks = tuple(sorted(state.blocks, key=lambda item: (item.start, item.end)))
        if blocks_signature(original_blocks) not in seen:
            seen.add(blocks_signature(original_blocks))
            all_candidates.append(original_blocks)
        frontier = [original_blocks]
        for _ in range(max(0, rounds)):
            next_frontier: List[Tuple[PlacedSleep, ...]] = []
            for variant in frontier:
                old_proxy, _ = context.plan_proxy(variant)
                proposed, count = _propose_shifts(
                    context, variant, original_blocks, old_proxy)
                total_proposals += count
                for candidate in proposed:
                    signature = blocks_signature(candidate)
                    if signature in seen:
                        continue
                    seen.add(signature)
                    total_accepted += 1
                    all_candidates.append(candidate)
                    next_frontier.append(candidate)
            frontier = next_frontier
            if not frontier:
                break
    return RefinementOutput(candidates=tuple(all_candidates),
                            proposals=total_proposals, accepted=total_accepted)
