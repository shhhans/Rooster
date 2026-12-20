"""Shared validation and causal history replay for Layer 2."""
from datetime import timedelta
import math

from app.contracts.time import interval

from .constants import REPLAY_HISTORY_HOURS, WARMUP_REQUIREMENT_HOURS
from .trajectory import Trajectory, habit_fixed_point, habit_sleep_spans, history_sleep_mask, replay


def validate_horizon(horizon_hours, grid_step_hours):
    if not isinstance(horizon_hours, (int, float)) or isinstance(horizon_hours, bool) \
            or not math.isfinite(horizon_hours) or not 0 < horizon_hours <= 24.0 * 30:
        raise ValueError('horizon_hours must be a positive number of hours')
    if not isinstance(grid_step_hours, (int, float)) or isinstance(grid_step_hours, bool) \
            or not math.isfinite(grid_step_hours) or not 0 < grid_step_hours <= 6.0:
        raise ValueError('grid_step_hours must be a positive number of hours')


class ReplayContext:
    """The same fixed-point anchor and history mask for each forward replay."""

    def __init__(self, snapshot, observed, t0, end):
        starts = [interval(record)[0] for record in observed]
        if not starts or min(starts) > t0 - timedelta(hours=WARMUP_REQUIREMENT_HOURS):
            raise ValueError('insufficient pre-reference history: observed sleep must reach at '
                             f'least {WARMUP_REQUIREMENT_HOURS:g} h before the reference time so the '
                             'causal averaging window is grounded in real history')
        profile = snapshot['profile']
        zone = profile.get('home_timezone', 'UTC')
        anchor = t0 - timedelta(hours=REPLAY_HISTORY_HOURS)
        spans = habit_sleep_spans(profile, zone, anchor - timedelta(days=2), anchor + timedelta(days=1))
        self.anchor = max((b for _, b in spans if b <= anchor), default=anchor)
        self.mask = history_sleep_mask(snapshot['events'], observed, profile, zone, self.anchor, t0)
        sleep_hours = (float(profile['_wake']) - float(profile['_bed'])) % 24.0
        self.initial = habit_fixed_point(24.0 - sleep_hours, sleep_hours)
        self.end = end

    def trajectory(self, blocks):
        return Trajectory(replay(self.mask + [interval(block) for block in blocks],
                                 self.anchor, self.end, anchor_state=self.initial))
