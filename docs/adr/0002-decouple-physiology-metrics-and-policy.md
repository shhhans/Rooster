# Decouple physiology prediction, outcome metrics, and planning policy

We separate Rooster's computation into three strictly one-way layers instead of mixing biological equations, subjective penalties, and search heuristics in the same modules:

1. **Physiology Model**: Pure objective state simulation from history and planned inputs (sleep pressure, circadian phase/amplitude, melatonin, sleep inertia, and **Sleep Feasibility**), with zero subjective weights, utility penalties, or duty-alertness loss terms.
2. **Outcome Metrics**: Transparent, uncombined per-dimension measurements computed from the physiology trace and **Timeline**—off-duty awake energy/duration, sleep quality and integrity, circadian recovery speed, and deviation from **Habit** / **Commitment**s—alongside per-dimension deltas against the user's **Baseline**.
3. **Policy / Agent**: Consumes the **Validity** gate (hard constraints + **Sleep Feasibility**) and the multi-dimensional **Efficacy** deltas to make and explain trade-offs, rather than relying on a single black-box scalar utility score.

## Consequences

- The physiology model can be calibrated and verified independently against sleep-science literature without planning heuristics distorting its outputs.
- Schedule verification uses a binary **Validity** gate plus transparent multi-dimensional deltas vs. **Baseline** (allowing clear Pareto wins and explicit surfacing of trade-offs) instead of brittle magic weights.
- Existing coupled scoring paths (`physiological_loss` integrated over `duty` spans, `utility = 100 * (1 - total)` in `engine.py`, and `S`-only `sleep_feasibility.py`) are treated as legacy debt to be migrated to this boundary.
