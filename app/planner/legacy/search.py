"""Stage 1: physics-pruned progressive beam search over free windows."""
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Sequence, Tuple

from .actions import WindowActionExpander
from .context import PlacedSleep, PlannerContext
from ..pareto import dominates, min_max_normalize


@dataclass(frozen=True)
class BeamState:
    physiology: Tuple[float, float]
    cursor: datetime
    blocks: Tuple[PlacedSleep, ...]
    proxy: Tuple[float, float, float]


@dataclass(frozen=True)
class BeamSearchOutput:
    terminals: Tuple[BeamState, ...]
    expanded_count: int
    terminal_count: int


def blocks_signature(blocks: Sequence[PlacedSleep]) -> Tuple[Tuple[datetime, datetime, str], ...]:
    return tuple((block.start, block.end, block.role)
                 for block in sorted(blocks, key=lambda item: (item.start, item.end)))


def diversity_order(items: Sequence[Tuple[Tuple[datetime, datetime, str], Tuple[float, ...]]]
                    ) -> List[Tuple[Tuple[datetime, datetime, str], Tuple[float, ...]]]:
    """Deterministic order: dimension extrema, normalized knee, then canonical."""
    if not items:
        return []
    ordered_by_sig = sorted(items, key=lambda item: item[0])
    chosen = []
    for dimension in range(len(ordered_by_sig[0][1])):
        best = min(ordered_by_sig,
                   key=lambda item: (-item[1][dimension], item[0]))
        if best not in chosen:
            chosen.append(best)
    lower = tuple(min(item[1][d] for item in ordered_by_sig)
                  for d in range(len(ordered_by_sig[0][1])))
    upper = tuple(max(item[1][d] for item in ordered_by_sig)
                  for d in range(len(ordered_by_sig[0][1])))
    normalized = min_max_normalize([item[1] for item in ordered_by_sig],
                                   lower=lower, upper=upper)
    knee = min(range(len(ordered_by_sig)), key=lambda index: (
        sum((1.0 - value) ** 2 for value in normalized[index]),
        ordered_by_sig[index][0]))
    if ordered_by_sig[knee] not in chosen:
        chosen.append(ordered_by_sig[knee])
    for item in ordered_by_sig:
        if item not in chosen:
            chosen.append(item)
    return chosen


def select_pareto_diverse(items: Sequence[Tuple[Tuple[datetime, datetime, str],
                                                Tuple[float, ...]]],
                          width: int) -> List[Tuple[Tuple[datetime, datetime, str],
                                                    Tuple[float, ...]]]:
    """Keep at most ``width`` entries via Pareto fronts + diversity order."""
    if width <= 0:
        return []
    dedup: Dict[Tuple[Tuple[datetime, datetime, str], ...], Tuple[float, ...]] = {}
    for signature, scores in sorted(items, key=lambda item: item[0]):
        if signature not in dedup:
            dedup[signature] = tuple(float(value) for value in scores)
    remaining = [(signature, scores) for signature, scores in dedup.items()]
    selected: List[Tuple[Tuple[datetime, datetime, str], Tuple[float, ...]]] = []
    while remaining and len(selected) < width:
        front = [item for item in remaining
                 if not any(dominates(other[1], item[1])
                            for other in remaining if other is not item)]
        for item in diversity_order(front):
            if len(selected) >= width:
                break
            selected.append(item)
        front_signatures = {item[0] for item in front}
        remaining = [item for item in remaining if item[0] not in front_signatures]
    return selected


def _prune_beam(states: Sequence[BeamState], width: int) -> List[BeamState]:
    by_signature: Dict[Tuple[Tuple[datetime, datetime, str], ...], BeamState] = {}
    for state in states:
        signature = blocks_signature(state.blocks)
        if signature not in by_signature:
            by_signature[signature] = state
    items = [(signature, state.proxy) for signature, state in by_signature.items()]
    selected = select_pareto_diverse(items, width)
    return [by_signature[signature] for signature, _ in selected]


def run_beam_search(context: PlannerContext, expanders: Sequence[WindowActionExpander],
                    *, beam_width: int) -> BeamSearchOutput:
    """Chronological beam over free windows: place actions or skip each window."""
    initial_proxy = context.proxy_scores((), state=context.initial_state,
                                         until=context.reference_time)
    beam = [BeamState(physiology=context.initial_state, cursor=context.reference_time,
                      blocks=(), proxy=initial_proxy)]
    expanded_count = 0
    for window_start, window_end in context.free_windows:
        window_hours = (window_end - window_start).total_seconds() / 3600.0
        expanded: List[BeamState] = []
        for state in beam:
            gap_hours = (window_start - state.cursor).total_seconds() / 3600.0
            state_at_window = context.advance_awake(state.physiology, gap_hours)
            phase_track = context.phase_track_for(state.blocks, window_end)
            # Skip branch: stay awake through the whole free window.
            skip_state = context.advance_awake(state_at_window, window_hours)
            skip_proxy = context.proxy_scores(
                state.blocks, state=skip_state, until=window_end)
            expanded.append(BeamState(
                physiology=skip_state, cursor=window_end, blocks=state.blocks,
                proxy=skip_proxy))
            for expander in expanders:
                if getattr(expander, 'accepts_prior_blocks', False):
                    actions = expander.expand(context, state_at_window,
                                              (window_start, window_end),
                                              phase_track, prior_blocks=state.blocks)
                else:
                    actions = expander.expand(context, state_at_window,
                                              (window_start, window_end),
                                              phase_track)
                for action in actions:
                    if not action.blocks:
                        continue
                    blocks = state.blocks + tuple(action.blocks)
                    proxy = context.proxy_scores(blocks, state=action.end_state,
                                                 until=window_end)
                    expanded.append(BeamState(
                        physiology=action.end_state, cursor=window_end,
                        blocks=blocks, proxy=proxy))
        expanded_count += len(expanded)
        beam = _prune_beam(expanded, beam_width)
    # Advance trailing blocked time to the horizon end and recompute proxies.
    terminal_states: List[BeamState] = []
    for state in beam:
        tail_hours = (context.end_time - state.cursor).total_seconds() / 3600.0
        final_state = context.advance_awake(state.physiology, tail_hours)
        final_proxy = context.proxy_scores(
            state.blocks, state=final_state, until=context.end_time)
        terminal_states.append(BeamState(
            physiology=final_state, cursor=context.end_time, blocks=state.blocks,
            proxy=final_proxy))
    terminals = [state for state in terminal_states if state.blocks]
    terminal_count = len(terminals)
    # Preserve deterministic Pareto-diverse terminal ordering.
    order = select_pareto_diverse(
        [(blocks_signature(state.blocks), state.proxy) for state in terminals],
        len(terminals))
    by_signature = {blocks_signature(state.blocks): state for state in terminals}
    terminals = [by_signature[signature] for signature, _ in order]
    return BeamSearchOutput(terminals=tuple(terminals),
                            expanded_count=expanded_count,
                            terminal_count=terminal_count)


def select_refinement_targets(terminals: Sequence[BeamState],
                              top_k: int) -> List[BeamState]:
    if top_k <= 0:
        return []
    items = [(blocks_signature(state.blocks), state.proxy) for state in terminals]
    selected = select_pareto_diverse(items, top_k)
    by_signature = {blocks_signature(state.blocks): state for state in terminals}
    return [by_signature[signature] for signature, _ in selected]
