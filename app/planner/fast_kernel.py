"""Experimental pure-numeric 6D minute kernel (prototype, Step 1).

This module is a read-only accelerator prototype for ``app.evaluation``: it
does not modify or replace the existing Layer 1/Layer 2 implementations.  It
reproduces the exact same physiological equations and evaluation conventions as
``evaluate_sleep_plan(..., enable_sleep_inertia=True)`` on a minute grid while
stripping the per-row dicts, ISO strings, SHA-256 digests and ``cliff_analysis``
from the hot path.

State propagated along events:
    ``(x, x_c, n, S, d, h)``

- ``(x, x_c, n)``: Forger99 circadian oscillator.  Under a constant-light
  segment ``n`` is advanced analytically (exact affine ODE) and ``(x, x_c)``
  with classical 1-minute RK4 (agreement with the original DOP853 dense
  solution is ~1e-11 on the 120 h Eva traces).
- ``(S, d)``: the UMP plan-B' homeostat/debt state, including the exact
  protective floor seam of ``advance_ump``.  The trace annotator ``(S, d)``
  state (which drives the sleep-inertia overlay) and the Layer 2 replay
  trajectory state (which drives ``ReserveScore`` and the gate/alertness) are
  both propagated; they have different documented initial anchors in the
  original evaluator.
- ``h``: McCauley et al. (2024) dynamic sleep inertia, seeded at 0 on the first
  trace row, driven during sleep by the left-edge base UMP alertness through
  Eq (7)+(9) ``dh/dt = -nu*(h - gamma*max(0, p_tilde - p_f))``.

One-time initialization (``build_state``, entrained baseline, ``ReplayContext``
mask/initial state, fixed event/light segments, local daytime spans, recovery
grid) is separated from ``evaluate(blocks)``.  Every evaluation is a pure
numeric forward pass over the candidate plan returning the Layer 2 metrics:
``W_eff``, ``>340 ms`` exceedance/AUC, rolling 24 h debt ``ReserveScore``, daily
phase ``CPD`` and the Strict Validity Gate (without ``cliff_analysis``).

This is an experiment prototype; it deliberately assumes the default forecast
path (no ongoing-session rewriting, no melatonin) used by the benchmark cases.
"""
from __future__ import annotations

from copy import deepcopy
import math
import time
from datetime import timedelta

import numpy as np

from app.contracts.time import dt, interval
from app.evaluation.constants import (
    CURVE_HISTORY_HOURS,
    D_4H,
    EQ17_ROUNDING_TOLERANCE_HOURS,
    EQ18_MIN_PLAN_HOURS,
    EQ18_SOL_MINUTES,
    GRID_STEP_HOURS,
    NAP_MAX_HOURS,
    PVT_IMPAIRMENT_RT_MS,
    RT_RESTED_MS,
    SOL_HARD_GATE_MINUTES,
)
from app.evaluation.gate import (
    duty_spans as _duty_spans,
    fixed_commitment_spans as _fixed_commitment_spans,
    flexible_commitment_spans as _flexible_commitment_spans,
)
from app.evaluation.replay_context import ReplayContext, validate_horizon
from app.evaluation.trajectory import habit_sleep_spans
from app.evaluation.waking import local_daytime_spans as _local_daytime_spans
from app.sleep_model.contracts import (
    compatibility_configuration,
    physiological_configuration,
)
from app.sleep_model.entrainment import entrained_baseline
from app.sleep_model.initialization import build_state
from app.sleep_model.literature import (
    CIRCADIAN_ORIGIN_HOURS,
    D0,
    D_MEAN_HABITUAL_BPRIME,
    D_SLEEP_ASYMPTOTE_BPRIME,
    HARMONIC_AMPLITUDES,
    MCCAULEY2024_SLEEP_INERTIA_PARAMETERS,
    SLEEP_DEBT_FLOOR,
    UMP_PARAMETERS,
    VL2021_DURATION_PARAMETERS,
    VL2021_SOL_PARAMETERS,
    state_from_sleep_history,
)
from app.sleep_model.normalize import normalize
from app.sleep_model.simulation import _simulation_segments
from app.sleep_model.sleep_forecast import forecast_sleep
from app.sleep_model.ump import PHASE_AMPLITUDE_FLOOR

__all__ = ['FastKernel', 'FastEvaluation']


# ---------------------------------------------------------------------------
# Kernel constants (copied from the locked Layer 1 equations; never retuned)
# ---------------------------------------------------------------------------
_U = float(UMP_PARAMETERS['U'])
_TAU_W = float(UMP_PARAMETERS['tau_w'])
_TAU_S = float(UMP_PARAMETERS['tau_s'])
_TAU_LA = float(UMP_PARAMETERS['tau_la'])
_KAPPA = float(UMP_PARAMETERS['kappa'])
_PHI = float(UMP_PARAMETERS['phi'])
_A_SL = float(VL2021_SOL_PARAMETERS['A_sl_minutes'])
_K_SL = float(VL2021_SOL_PARAMETERS['k_sl_per_ms'])
_A_SD = float(VL2021_DURATION_PARAMETERS['A_sd_ms'])
_K_SD = float(VL2021_DURATION_PARAMETERS['kappa_sd_ms'])
_PHI_SD = float(VL2021_DURATION_PARAMETERS['phi_sd_hours'])
_TWO_PI = 2.0 * math.pi
_ASYM = float(D_SLEEP_ASYMPTOTE_BPRIME)
_FLOOR = float(SLEEP_DEBT_FLOOR)
_BRANCH_COEF = _TAU_S / (_TAU_LA - _TAU_S)
_NU = float(MCCAULEY2024_SLEEP_INERTIA_PARAMETERS['nu'])
_GAMMA = float(MCCAULEY2024_SLEEP_INERTIA_PARAMETERS['gamma'])
_XI_H = float(MCCAULEY2024_SLEEP_INERTIA_PARAMETERS['xi_h'])
_P_F = float(MCCAULEY2024_SLEEP_INERTIA_PARAMETERS['p_f'])

# Forger99 parameters (verbatim from app.sleep_model.circadian)
_PI12 = math.pi / 12.0
_MU = 0.23
_GG = 33.75
_ALPHA_0 = 0.05
_PEXP = 0.5
_I0 = 9500.0
_K_LIGHT = 0.55
_BETA = 0.0075
_W2 = (24.0 / (0.99669 * 24.2)) ** 2
_FOUR_THIRDS = 4.0 / 3.0

_US_PER_SEC = 1_000_000
_US_PER_MIN = 60_000_000
_US_PER_HOUR = 3_600_000_000
_US_PER_DAY = 86_400_000_000


# ---------------------------------------------------------------------------
# Time helpers (integer microseconds relative to t0)
# ---------------------------------------------------------------------------
def _to_us(instant, origin):
    delta = instant - origin
    return (delta.days * 86400 + delta.seconds) * _US_PER_SEC + delta.microseconds


def _us_to_hours(us):
    return us / 1_000_000.0 / 3600.0


def _merge_intervals_us(intervals):
    out = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _subtract_intervals_us(spans, cuts):
    remaining = []
    merged_cuts = _merge_intervals_us(cuts)
    for start, end in _merge_intervals_us(spans):
        cursor = start
        for cut_start, cut_end in merged_cuts:
            if cut_end <= cursor:
                continue
            if cut_start >= end:
                break
            if cut_start > cursor:
                remaining.append((cursor, min(cut_start, end)))
            cursor = max(cursor, cut_end)
            if cursor >= end:
                break
        if cursor < end:
            remaining.append((cursor, end))
    return _merge_intervals_us(remaining)


def _overlap_hours_between(a_spans, b_spans):
    total = 0.0
    index_b = 0
    for a_start, a_end in a_spans:
        for index in range(index_b, len(b_spans)):
            b_start, b_end = b_spans[index]
            if b_end <= a_start:
                index_b = index + 1
                continue
            if b_start >= a_end:
                break
            total += (min(a_end, b_end) - max(a_start, b_start)) / 1_000_000.0 / 3600.0
    return total


def _clock_hours_from_local_us(local_us):
    """Exact analogue of ``local_clock_hours`` from microseconds since midnight."""
    arr = np.asarray(local_us, dtype=np.int64)
    hour = arr // 3_600_000_000
    rem = arr % 3_600_000_000
    minute = rem // 60_000_000
    rem = rem % 60_000_000
    second = rem // 1_000_000
    micro = rem % 1_000_000
    result = (hour.astype(np.float64) + minute.astype(np.float64) / 60.0
              + second.astype(np.float64) / 3600.0
              + micro.astype(np.float64) / 3.6e9)
    if result.ndim == 0:
        return float(result)
    return result


# ---------------------------------------------------------------------------
# Pure-numeric physiology kernels
# ---------------------------------------------------------------------------
def _sleep_branch_scalar(S, d, t):
    L_inf = _U * _ASYM
    L_seg = _U * d
    e_la = math.exp(-t / _TAU_LA)
    e_s = math.exp(-t / _TAU_S)
    L_t = L_inf + (L_seg - L_inf) * e_la
    S_t = (L_t + (S - L_seg) * e_s
           + (L_seg - L_inf) * _BRANCH_COEF * (e_la - e_s))
    d_t = _ASYM + (d - _ASYM) * e_la
    return S_t, d_t


def _advance_ump_scalar(S, d, hours, asleep):
    if hours == 0.0:
        return S, d
    if not asleep:
        return (_U - (_U - S) * math.exp(-hours / _TAU_W),
                1.0 - (1.0 - d) * math.exp(-hours / _TAU_LA))
    if d <= _FLOOR:
        L_floor = _U * _FLOOR
        return (L_floor + (S - L_floor) * math.exp(-hours / _TAU_S), _FLOOR)
    t_star = -_TAU_LA * math.log((_FLOOR - _ASYM) / (d - _ASYM))
    if hours > t_star:
        S_star, _ = _sleep_branch_scalar(S, d, t_star)
        L_floor = _U * _FLOOR
        return (L_floor + (S_star - L_floor) * math.exp(-(hours - t_star) / _TAU_S),
                _FLOOR)
    return _sleep_branch_scalar(S, d, hours)


def _sleep_branch_array(S, d, t):
    L_inf = _U * _ASYM
    L_seg = _U * d
    e_la = np.exp(-t / _TAU_LA)
    e_s = np.exp(-t / _TAU_S)
    L_t = L_inf + (L_seg - L_inf) * e_la
    S_t = (L_t + (S - L_seg) * e_s
           + (L_seg - L_inf) * _BRANCH_COEF * (e_la - e_s))
    d_t = _ASYM + (d - _ASYM) * e_la
    return S_t, d_t


def _advance_ump_arrays(S, d, asleep, hours):
    """Vectorized exact ``advance_ump`` (plan B') for arrays of equal shape."""
    S = np.asarray(S, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    hours = np.asarray(hours, dtype=np.float64)
    asleep = np.asarray(asleep, dtype=bool)
    shape = np.broadcast(S, d, hours, asleep).shape
    S_out = np.empty(shape, dtype=np.float64)
    d_out = np.empty(shape, dtype=np.float64)
    wake = ~asleep
    if np.any(wake):
        Sw = S[wake] if S.shape == shape else np.broadcast_to(S, shape)[wake]
        dw = d[wake] if d.shape == shape else np.broadcast_to(d, shape)[wake]
        hw = hours[wake] if hours.shape == shape else np.broadcast_to(hours, shape)[wake]
        S_wake = _U - (_U - Sw) * np.exp(-hw / _TAU_W)
        d_wake = 1.0 - (1.0 - dw) * np.exp(-hw / _TAU_LA)
        zero = hw == 0.0
        if np.any(zero):
            S_wake = np.where(zero, Sw, S_wake)
            d_wake = np.where(zero, dw, d_wake)
        S_out[wake] = S_wake
        d_out[wake] = d_wake
    if np.any(asleep):
        Ss = S[asleep] if S.shape == shape else np.broadcast_to(S, shape)[asleep]
        ds = d[asleep] if d.shape == shape else np.broadcast_to(d, shape)[asleep]
        hs = hours[asleep] if hours.shape == shape else np.broadcast_to(hours, shape)[asleep]
        clamped = ds <= _FLOOR
        L_floor = _U * _FLOOR
        S_clamped = L_floor + (Ss - L_floor) * np.exp(-hs / _TAU_S)
        # d > floor branch
        safe_d = np.where(clamped, _FLOOR + 1e-9, ds)
        t_star = -_TAU_LA * np.log((_FLOOR - _ASYM) / (safe_d - _ASYM))
        S_free, d_free = _sleep_branch_array(Ss, ds, hs)
        S_star, _ = _sleep_branch_array(Ss, ds, t_star)
        after = (~clamped) & (hs > t_star)
        S_after = L_floor + (S_star - L_floor) * np.exp(-(hs - t_star) / _TAU_S)
        S_sleep = np.where(clamped, S_clamped, np.where(after, S_after, S_free))
        d_sleep = np.where(clamped, _FLOOR, np.where(after, _FLOOR, d_free))
        zero = hs == 0.0
        if np.any(zero):
            S_sleep = np.where(zero, Ss, S_sleep)
            d_sleep = np.where(zero, ds, d_sleep)
        S_out[asleep] = S_sleep
        d_out[asleep] = d_sleep
    if shape == ():
        return float(S_out), float(d_out)
    return S_out, d_out


def _advance_sleep_inertia_scalar(h, hours, asleep, alertness_ms):
    if hours == 0.0:
        return h
    if not asleep:
        return h * math.exp(-_NU * hours)
    equilibrium = _GAMMA * max(0.0, alertness_ms - _P_F)
    return equilibrium + (h - equilibrium) * math.exp(-_NU * hours)


def _circadian_c_raw(tc):
    """Eq (S2) five-harmonic process evaluated at raw circadian time ``tc``."""
    arr = np.asarray(tc, dtype=np.float64)
    tcm = np.mod(arr, 24.0)
    total = np.zeros_like(tcm, dtype=np.float64)
    for i, amplitude in enumerate(HARMONIC_AMPLITUDES, 1):
        total = total + amplitude * np.sin(i * _TWO_PI * (tcm + _PHI) / 24.0)
    if tcm.ndim == 0:
        return float(total)
    return total


def _alertness_arrays(S_ms, clock_hours, phase_offset):
    tc = clock_hours - CIRCADIAN_ORIGIN_HOURS + phase_offset
    return S_ms + _KAPPA * _circadian_c_raw(tc)


# ---------------------------------------------------------------------------
# Evaluation result container
# ---------------------------------------------------------------------------
class FastEvaluation:
    """Lightweight numeric evaluation result (no digests or ISO strings)."""

    __slots__ = (
        'trace_times_us', 'x', 'xc', 'n', 'S_ms', 'd', 'h', 'RT_eff',
        'alertness_ms', 'phase_offset_hours', 'asleep', 'light_lux',
        'w_eff', 'supra_exceedance_hours', 'supra_auc_ms_hours',
        'pvt_mean_rt_ms', 'pvt_p95_rt_ms', 'pvt_max_rt_ms',
        'mean_reciprocal_rt_per_s', 'non_duty_awake_hours',
        'local_daytime_coverage_hours', 'local_daytime_coverage_fraction',
        'flexible_commitment_overlap_hours', 'habit_deviation_hours',
        'sample_starts_us', 'sample_ends_us', 'sample_rt_ms',
        'd_bar', 'reserve_score', 'd_bar_end', 'd_instant_end',
        'cpd_x_hours', 'cpd_y_hours', 'cpd_hours', 'mean_cpd_hours',
        'max_cpd_hours', 'gate_passed', 'gate_criteria',
        'block_failure_codes', 'block_sol_minutes',
        'block_spontaneous_hours', 'block_planned_hours', 'block_tracks',
        'stage_timings_ms',
    )


# ---------------------------------------------------------------------------
# Fast kernel
# ---------------------------------------------------------------------------
class FastKernel:
    """One-time initialization + numeric minute-grid candidate evaluation."""

    def __init__(self, timeline_snapshot, *, reference_time_utc,
                 horizon_hours=120.0, grid_step_hours=GRID_STEP_HOURS,
                 physiology_config=None, enable_sleep_inertia=True):
        validate_horizon(horizon_hours, grid_step_hours)
        if not isinstance(timeline_snapshot, dict):
            raise TypeError('timeline_snapshot must be a snapshot dict')
        if 'now_utc' not in timeline_snapshot:
            raise ValueError('timeline_snapshot missing required field: now_utc')
        if not isinstance(enable_sleep_inertia, bool):
            raise ValueError('enable_sleep_inertia must be boolean')
        effective_config = physiology_config
        if isinstance(physiology_config, dict) and 'enable_sleep_inertia' in physiology_config:
            configured = physiology_config['enable_sleep_inertia']
            if not isinstance(configured, bool):
                raise ValueError('enable_sleep_inertia must be boolean')
            if configured is False or enable_sleep_inertia is False:
                enable_sleep_inertia = False
                if configured is True:
                    effective_config = {key: value for key, value in physiology_config.items()
                                        if key != 'enable_sleep_inertia'}
        physio = physiological_configuration(effective_config)
        if enable_sleep_inertia:
            physio['enable_sleep_inertia'] = True
        self.config = compatibility_configuration(physio)
        self.enable_sleep_inertia = bool(self.config.get('enable_sleep_inertia', False))
        self.t0 = dt(reference_time_utc)
        self.now = dt(timeline_snapshot['now_utc'])
        if self.t0 < self.now:
            raise ValueError('reference_time_utc precedes the snapshot knowledge cutoff; '
                             'Layer 2 evaluates causally forward of the known history')
        self.end = self.t0 + timedelta(hours=float(horizon_hours))
        self.horizon_hours = float(horizon_hours)
        self.grid_step_hours = float(grid_step_hours)
        self.horizon_us = _to_us(self.end, self.t0)
        self.sim_start_us = _to_us(self.now, self.t0)
        self.end_us = self.horizon_us

        # Normalized snapshot (events independent of candidate blocks).
        self.norm_snapshot, _, _ = normalize(deepcopy(timeline_snapshot), [], self.now)
        self.profile = self.norm_snapshot['profile']
        self.events = self.norm_snapshot['events']
        self.home_timezone = self.profile.get('home_timezone', 'UTC')
        self.observed_sleep = [dict(e, source='observed') for e in self.events
                               if e['kind'] == 'sleep_actual']
        self.annotate_initial = state_from_sleep_history(
            [interval(record) for record in self.observed_sleep],
            anchor_utc=self.now,
        )

        # One-time heavy initializations.
        self.state, _ = build_state(self.norm_snapshot, self.now, self.config)
        self.baseline = entrained_baseline(self.profile, self.config)
        self.replay_context = ReplayContext(
            self.norm_snapshot, self.observed_sleep, self.t0, self.end)
        self.replay_anchor_us = _to_us(self.replay_context.anchor, self.t0)
        self.replay_initial = self.replay_context.initial
        mask = self.replay_context.mask
        self.mask_spans_us = [(_to_us(a, self.t0), _to_us(b, self.t0)) for a, b in mask]

        # Orbit arrays for the fast exact-nearest-sample lookup.
        orbit = np.asarray(self.baseline.orbit, dtype=np.float64)
        self._orbit = orbit
        self._orbit_hours = orbit[:, 0]
        self._orbit_x = orbit[:, 1]
        self._orbit_xc = orbit[:, 2]
        theta = -np.arctan2(self._orbit_xc, self._orbit_x)
        dtheta = np.diff(np.concatenate([theta, theta[:1]]))
        dtheta = (dtheta + math.pi) % _TWO_PI - math.pi
        if np.all(dtheta > 0.0):
            self._orbit_theta = theta[0] + np.concatenate([[0.0], np.cumsum(dtheta[:-1])])
            self._angle_lookup_ok = True
        else:
            self._orbit_theta = None
            self._angle_lookup_ok = False
        following = (np.arange(len(orbit)) + 1) % len(orbit)
        previous = (np.arange(len(orbit)) - 1) % len(orbit)
        self._orbit_step = ((self._orbit_hours[following] - self._orbit_hours[previous]) % 24.0) / 2.0
        with np.errstate(divide='ignore', invalid='ignore'):
            self._orbit_speed_x = ((self._orbit_x[following] - self._orbit_x[previous])
                                   / (2.0 * self._orbit_step))
            self._orbit_speed_xc = ((self._orbit_xc[following] - self._orbit_xc[previous])
                                    / (2.0 * self._orbit_step))
        self._orbit_speed_sq = (self._orbit_speed_x * self._orbit_speed_x
                                + self._orbit_speed_xc * self._orbit_speed_xc)
        self._orbit_half = 5
        self._orbit_offsets = np.arange(-self._orbit_half, self._orbit_half + 1)
        self._cbtmin = float(self.baseline.cbtmin_local_hour)

        # Fixed event / light segments and base row lattice.
        self.duty_us = self._events_to_spans(_duty_spans(self.events))
        self.fixed_us = self._events_to_spans(_fixed_commitment_spans(self.events))
        self.flexible_us = self._events_to_spans(_flexible_commitment_spans(self.events))
        self.daytime_us = self._events_to_spans(
            _local_daytime_spans(self.t0, self.end, self.home_timezone, self.events))
        habit_spans = habit_sleep_spans(
            self.profile, self.home_timezone, self.t0, self.end)
        self.habit_spans_us = _merge_intervals_us(
            [(_to_us(a, self.t0), _to_us(b, self.t0)) for a, b in habit_spans])
        self.fixed_duty_and_commitment = self.duty_us + self.fixed_us

        markers = [dt(m['time_utc']) for m in self.norm_snapshot.get('task_markers', [])
                   if self.now <= dt(m['time_utc']) < self.end]
        markers.append(self.t0)
        self._fixed_segments = _simulation_segments(
            self.now, self.end, [], self.events, self.profile, self.config,
            history=False, markers=markers)
        # Convert fixed segments to relative microseconds.
        self._fixed_left_us = []
        self._fixed_right_us = []
        self._fixed_awake_light = []
        for left, right, _asleep, _source, light, _ls in self._fixed_segments:
            self._fixed_left_us.append(_to_us(left, self.t0))
            self._fixed_right_us.append(_to_us(right, self.t0))
            self._fixed_awake_light.append(float(light))
        self._fixed_left_us = np.asarray(self._fixed_left_us, dtype=np.int64)
        self._fixed_right_us = np.asarray(self._fixed_right_us, dtype=np.int64)
        self._fixed_awake_light = np.asarray(self._fixed_awake_light, dtype=np.float64)
        self._fixed_boundaries_us = np.concatenate(
            [self._fixed_left_us, self._fixed_right_us[-1:]])
        self._fixed_boundaries_us = np.unique(self._fixed_boundaries_us)

        # Local timezone offset state (piecewise constant across fixed segments).
        tz_boundaries = self._fixed_boundaries_us.astype(np.int64)
        offsets = np.empty(len(self._fixed_segments), dtype=np.int64)
        from zoneinfo import ZoneInfo
        home_zone = ZoneInfo(self.home_timezone)
        for index, (left, right, *_rest) in enumerate(self._fixed_segments):
            mid = left + (right - left) / 2
            offsets[index] = int(round(mid.astimezone(home_zone).utcoffset().total_seconds()
                                       * _US_PER_SEC))
        self._tz_left_us = self._fixed_left_us.copy()
        self._tz_offsets_us = offsets
        assert len(self._tz_left_us) == len(self._tz_offsets_us)
        t0_utc = self.t0
        self._t0_utc_sod_us = (
            (t0_utc.hour * 3600 + t0_utc.minute * 60 + t0_utc.second)
            * _US_PER_SEC + t0_utc.microsecond)

        # Base simulation rows: fixed boundaries + every UTC exact minute inside.
        rows = set(int(x) for x in self._fixed_boundaries_us.tolist())
        first_minute = self.now.replace(second=0, microsecond=0)
        if first_minute < self.now:
            first_minute += timedelta(minutes=1)
        cursor = first_minute
        while cursor < self.end:
            rows.add(_to_us(cursor, self.t0))
            cursor += timedelta(minutes=1)
        rows.add(0 if self.now == self.t0 else self.sim_start_us)
        rows.add(self.end_us)
        self._base_rows_us = np.array(sorted(rows), dtype=np.int64)
        self._base_row_set = rows
        self._base_clock_hours = self._clock_hours(self._base_rows_us)

        # Recovery curve grid (independent of the candidate plan).
        grid_start = self.t0 - timedelta(hours=CURVE_HISTORY_HOURS)
        span_h = (self.end - grid_start).total_seconds() / 3600.0
        count = int(math.floor(span_h / self.grid_step_hours + 1e-9))
        grid_dts = [grid_start + timedelta(hours=self.grid_step_hours * i)
                    for i in range(count + 1)]
        if grid_dts[-1] < self.end - timedelta(seconds=1e-6):
            grid_dts.append(self.end)
        self._grid_us = np.array([_to_us(x, self.t0) for x in grid_dts], dtype=np.int64)

        # Time grid for wake-threshold scans (same floats as the scalar kernel).
        grid_hours = 0.05
        steps = int(math.ceil(18.0 / grid_hours))
        self._natural_grid = np.array(
            [min(i * grid_hours, 18.0) for i in range(1, steps + 1)], dtype=np.float64)

    def _events_to_spans(self, spans):
        return [(_to_us(a, self.t0), _to_us(b, self.t0)) for a, b in spans]

    # -- time / clock helpers ------------------------------------------------
    def _local_us(self, rel_us):
        arr = np.asarray(rel_us, dtype=np.int64)
        idx = np.searchsorted(self._tz_left_us, arr, side='right') - 1
        idx = np.clip(idx, 0, len(self._tz_offsets_us) - 1)
        offsets = self._tz_offsets_us[idx]
        return (self._t0_utc_sod_us + arr + offsets) % _US_PER_DAY

    def _clock_hours(self, rel_us):
        return _clock_hours_from_local_us(self._local_us(rel_us))

    def _utc_clock_hours(self, rel_us):
        return _clock_hours_from_local_us(
            (self._t0_utc_sod_us + np.asarray(rel_us, dtype=np.int64)) % _US_PER_DAY)

    def _offset_hours_at_us(self, rel_us):
        idx = int(np.searchsorted(self._tz_left_us, rel_us, side='right') - 1)
        idx = max(0, min(idx, len(self._tz_offsets_us) - 1))
        return self._tz_offsets_us[idx] / 1_000_000.0 / 3600.0

    # -- orbit lookup --------------------------------------------------------
    def _orbit_hours_fast(self, x, xc):
        """Fast nearest-sample lookup, equal to ``baseline_orbit_hours``."""
        count = len(self._orbit_hours)
        if not self._angle_lookup_ok:
            from app.sleep_model.ump import baseline_orbit_hours
            return baseline_orbit_hours(x, xc, self._orbit)
        half = self._orbit_half
        qtheta = -np.arctan2(xc, x)
        base = self._orbit_theta[0]
        qadj = base + ((qtheta - base) % _TWO_PI)
        pos = np.searchsorted(self._orbit_theta, qadj)
        np.minimum(pos, count - 1, out=pos)
        cand = (pos[:, None] + self._orbit_offsets[None, :]) % count
        dist = ((x[:, None] - self._orbit_x[cand]) ** 2
                + (xc[:, None] - self._orbit_xc[cand]) ** 2)
        best_pos_in_window = np.argmin(dist, axis=1)
        best = cand[np.arange(len(x)), best_pos_in_window]
        # If the local optimum touches the search boundary, fall back to the
        # exact global nearest search for those rows (rare / never on orbit).
        edge = (best_pos_in_window == 0) | (best_pos_in_window == 2 * half)
        if np.any(edge):
            from app.sleep_model.ump import baseline_orbit_hours
            exact = baseline_orbit_hours(x[edge], xc[edge], self._orbit)
            # Recover the same projected hours directly from the exact helper.
            best = best.astype(np.int64, copy=True)
            edge_idx = np.nonzero(edge)[0]
            # Only the hour values are needed; use them directly below.
            fallback_hours = exact
        else:
            edge_idx = None
            fallback_hours = None
        step = self._orbit_step[best]
        speed_x = self._orbit_speed_x[best]
        speed_xc = self._orbit_speed_xc[best]
        speed_sq = self._orbit_speed_sq[best]
        with np.errstate(divide='ignore', invalid='ignore'):
            delta = ((x - self._orbit_x[best]) * speed_x
                     + (xc - self._orbit_xc[best]) * speed_xc) / speed_sq
        delta = np.maximum(-step, np.minimum(step, delta))
        hours = self._orbit_hours[best]
        result = np.where((step <= 0.0) | (speed_sq <= 0.0), hours % 24.0,
                          (hours + delta) % 24.0)
        if edge_idx is not None:
            result = result.copy()
            result[edge_idx] = fallback_hours
        return result

    def _phase_offsets(self, x, xc, clock_hours):
        valid = np.isfinite(x) & np.isfinite(xc) & (np.hypot(x, xc) >= PHASE_AMPLITUDE_FLOOR)
        offsets = np.zeros(len(x), dtype=np.float64)
        if np.any(valid):
            orbit_hour = self._orbit_hours_fast(x[valid], xc[valid])
            local_hour = clock_hours[valid]
            nominal = ((local_hour - self._cbtmin + 12.0) % 24.0) - 12.0
            body = ((orbit_hour - self._cbtmin + 12.0) % 24.0) - 12.0
            offsets[valid] = ((body - nominal + 12.0) % 24.0) - 12.0
        return offsets, valid

    # -- candidate segmentation + circadian integration ----------------------
    def _build_trace_segments(self, forecast_sleeps_us):
        sleep_spans = _merge_intervals_us(forecast_sleeps_us)
        boundaries = list(self._fixed_boundaries_us.tolist())
        for a, b in sleep_spans:
            if self.sim_start_us < a < self.end_us:
                boundaries.append(a)
            if self.sim_start_us < b < self.end_us:
                boundaries.append(b)
        boundaries = sorted(set(boundaries))
        # fixed segment lookup helper by left boundary
        fixed_left = self._fixed_left_us
        seg_left = []
        seg_right = []
        seg_asleep = []
        seg_light = []
        span_i = 0
        n_spans = len(sleep_spans)
        fixed_i = 0
        for left, right in zip(boundaries, boundaries[1:]):
            if right <= left:
                continue
            # locate fixed segment containing this interval
            while fixed_i + 1 < len(fixed_left) and fixed_left[fixed_i + 1] <= left:
                fixed_i += 1
            while span_i < n_spans and sleep_spans[span_i][1] <= left:
                span_i += 1
            asleep = (span_i < n_spans and sleep_spans[span_i][0] <= left
                      and right <= sleep_spans[span_i][1])
            seg_left.append(left)
            seg_right.append(right)
            seg_asleep.append(asleep)
            seg_light.append(0.0 if asleep else float(self._fixed_awake_light[fixed_i]))
        return (np.asarray(seg_left, dtype=np.int64),
                np.asarray(seg_right, dtype=np.int64),
                np.asarray(seg_asleep, dtype=bool),
                np.asarray(seg_light, dtype=np.float64),
                sleep_spans)

    def _row_times_for(self, seg_left):
        # Candidate boundaries are free of sleep boundaries already in base.
        extra = [int(x) for x in seg_left if int(x) not in self._base_row_set]
        if not extra:
            return self._base_rows_us
        merged = sorted(set(self._base_rows_us.tolist()) | set(extra))
        return np.array(merged, dtype=np.int64)

    def _integrate_circadian(self, row_us, seg_left, seg_right, seg_asleep, seg_light):
        """Advance Forger99 (x, x_c, n): analytic n, 1-minute RK4 (x, x_c)."""
        n_rows = len(row_us)
        x_list = [0.0] * n_rows
        xc_list = [0.0] * n_rows
        n_list = [0.0] * n_rows
        x = float(self.state['x'])
        xc = float(self.state['xc'])
        n = float(self.state['n'])
        x_list[0] = x
        xc_list[0] = xc
        n_list[0] = n
        seg_idx_for_row = np.searchsorted(seg_left, row_us, side='right') - 1
        np.maximum(seg_idx_for_row, 0, out=seg_idx_for_row)
        row_us_list = row_us.tolist()
        seg_idx_list = seg_idx_for_row.tolist()
        n_segments = len(seg_left)
        # Per-segment constant-light metadata.
        seg_meta = []
        for j in range(n_segments):
            light = float(seg_light[j])
            alpha = _ALPHA_0 * (light / _I0) ** _PEXP
            Bpref = _GG * alpha
            n_eq = alpha / (alpha + _BETA)
            rate = 60.0 * (alpha + _BETA)
            e_unit = math.exp(-rate * (1.0 / 60.0))
            e_mid_unit = math.exp(-rate * (1.0 / 60.0) * 0.5)
            seg_meta.append((Bpref, n_eq, rate, e_unit, e_mid_unit))
        PI12 = _PI12
        MU = _MU
        W2 = _W2
        K = _K_LIGHT
        C43 = _FOUR_THIRDS
        H = 1.0 / 60.0
        H2 = H * 0.5
        H6 = H / 6.0
        diffs = np.diff(row_us)
        unit_steps = bool(len(diffs) == 0 or np.all(diffs == _US_PER_MIN))
        if unit_steps:
            Bpref, n_eq, rate, e, e_mid = seg_meta[seg_idx_list[0]]
            cur_j = seg_idx_list[0]
            for k in range(n_rows - 1):
                j = seg_idx_list[k]
                if j != cur_j:
                    cur_j = j
                    Bpref, n_eq, rate, e, e_mid = seg_meta[j]
                nd = n - n_eq
                n_mid = n_eq + nd * e_mid
                n2 = n_eq + nd * e
                B1 = Bpref * (1.0 - n)
                Bm = Bpref * (1.0 - n_mid)
                B2 = Bpref * (1.0 - n2)
                B = B1 * (1.0 - 0.4 * x) * (1.0 - 0.4 * xc)
                k1x = PI12 * (xc + B)
                k1c = PI12 * (MU * (xc - C43 * xc * xc * xc) - x * (W2 + K * B))
                x2 = x + H2 * k1x
                xc2 = xc + H2 * k1c
                B = Bm * (1.0 - 0.4 * x2) * (1.0 - 0.4 * xc2)
                k2x = PI12 * (xc2 + B)
                k2c = PI12 * (MU * (xc2 - C43 * xc2 * xc2 * xc2) - x2 * (W2 + K * B))
                x3 = x + H2 * k2x
                xc3 = xc + H2 * k2c
                B = Bm * (1.0 - 0.4 * x3) * (1.0 - 0.4 * xc3)
                k3x = PI12 * (xc3 + B)
                k3c = PI12 * (MU * (xc3 - C43 * xc3 * xc3 * xc3) - x3 * (W2 + K * B))
                x4 = x + H * k3x
                xc4 = xc + H * k3c
                B = B2 * (1.0 - 0.4 * x4) * (1.0 - 0.4 * xc4)
                k4x = PI12 * (xc4 + B)
                k4c = PI12 * (MU * (xc4 - C43 * xc4 * xc4 * xc4) - x4 * (W2 + K * B))
                x = x + H6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                xc = xc + H6 * (k1c + 2.0 * k2c + 2.0 * k3c + k4c)
                n = n2
                x_list[k + 1] = x
                xc_list[k + 1] = xc
                n_list[k + 1] = n
        else:
            cur_j = seg_idx_list[0]
            Bpref, n_eq, rate, e_unit, e_mid_unit = seg_meta[cur_j]
            for k in range(n_rows - 1):
                j = seg_idx_list[k]
                if j != cur_j:
                    cur_j = j
                    Bpref, n_eq, rate, e_unit, e_mid_unit = seg_meta[j]
                diff_us = row_us_list[k + 1] - row_us_list[k]
                if diff_us == _US_PER_MIN:
                    h = H
                    h2 = H2
                    h6 = H6
                    e = e_unit
                    e_mid = e_mid_unit
                else:
                    h = diff_us / 1_000_000.0 / 3600.0
                    h2 = h * 0.5
                    h6 = h / 6.0
                    e = math.exp(-rate * h)
                    e_mid = math.exp(-rate * h2)
                n_mid = n_eq + (n - n_eq) * e_mid
                n2 = n_eq + (n - n_eq) * e
                B = Bpref * (1.0 - n) * (1.0 - 0.4 * x) * (1.0 - 0.4 * xc)
                k1x = PI12 * (xc + B)
                k1c = PI12 * (MU * (xc - C43 * xc * xc * xc) - x * (W2 + K * B))
                x2 = x + h2 * k1x
                xc2 = xc + h2 * k1c
                B = Bpref * (1.0 - n_mid) * (1.0 - 0.4 * x2) * (1.0 - 0.4 * xc2)
                k2x = PI12 * (xc2 + B)
                k2c = PI12 * (MU * (xc2 - C43 * xc2 * xc2 * xc2) - x2 * (W2 + K * B))
                x3 = x + h2 * k2x
                xc3 = xc + h2 * k2c
                B = Bpref * (1.0 - n_mid) * (1.0 - 0.4 * x3) * (1.0 - 0.4 * xc3)
                k3x = PI12 * (xc3 + B)
                k3c = PI12 * (MU * (xc3 - C43 * xc3 * xc3 * xc3) - x3 * (W2 + K * B))
                x4 = x + h * k3x
                xc4 = xc + h * k3c
                B = Bpref * (1.0 - n2) * (1.0 - 0.4 * x4) * (1.0 - 0.4 * xc4)
                k4x = PI12 * (xc4 + B)
                k4c = PI12 * (MU * (xc4 - C43 * xc4 * xc4 * xc4) - x4 * (W2 + K * B))
                x = x + h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                xc = xc + h6 * (k1c + 2.0 * k2c + 2.0 * k3c + k4c)
                n = n2
                x_list[k + 1] = x
                xc_list[k + 1] = xc
                n_list[k + 1] = n
        return (np.asarray(x_list), np.asarray(xc_list), np.asarray(n_list),
                seg_idx_for_row)

    def _annotate_ump_states(self, row_us, seg_idx, seg_left, seg_right, seg_asleep):
        """Vectorized trace-annotator UMP ``(S, d)`` on every row."""
        n_segments = len(seg_left)
        seg_start_S = np.empty(n_segments, dtype=np.float64)
        seg_start_d = np.empty(n_segments, dtype=np.float64)
        S_state, d_state = float(self.annotate_initial[0]), float(self.annotate_initial[1])
        for j in range(n_segments):
            seg_start_S[j] = S_state
            seg_start_d[j] = d_state
            dur_h = _us_to_hours(int(seg_right[j]) - int(seg_left[j]))
            S_state, d_state = _advance_ump_scalar(S_state, d_state, dur_h, bool(seg_asleep[j]))
        offsets_h = ((row_us - seg_left[seg_idx]).astype(np.float64)
                     / 1_000_000.0 / 3600.0)
        S_arr, d_arr = _advance_ump_arrays(
            seg_start_S[seg_idx], seg_start_d[seg_idx], seg_asleep[seg_idx], offsets_h)
        return S_arr, d_arr

    # -- Layer 2 UMP trajectory ---------------------------------------------
    def _build_trajectory(self, raw_block_spans_us):
        spans = list(self.mask_spans_us) + list(raw_block_spans_us)
        spans = _merge_intervals_us(span for span in spans
                                    if span[0] < self.end_us and span[1] > self.replay_anchor_us)
        points = {int(self.replay_anchor_us), int(self.end_us)}
        for a, b in spans:
            if self.replay_anchor_us < a < self.end_us:
                points.add(int(a))
            if self.replay_anchor_us < b < self.end_us:
                points.add(int(b))
        times = sorted(points)
        starts = np.empty(len(times) - 1, dtype=np.int64)
        ends = np.empty(len(times) - 1, dtype=np.int64)
        asleep_arr = np.empty(len(times) - 1, dtype=bool)
        S_arr = np.empty(len(times) - 1, dtype=np.float64)
        d_arr = np.empty(len(times) - 1, dtype=np.float64)
        state = (float(self.replay_initial[0]), float(self.replay_initial[1]))
        span_i = 0
        n_spans = len(spans)
        for index, (left_us, right_us) in enumerate(zip(times, times[1:])):
            while span_i < n_spans and spans[span_i][1] <= left_us:
                span_i += 1
            asleep = (span_i < n_spans and spans[span_i][0] <= left_us < spans[span_i][1])
            starts[index] = left_us
            ends[index] = right_us
            asleep_arr[index] = asleep
            S_arr[index] = state[0]
            d_arr[index] = state[1]
            state = _advance_ump_scalar(state[0], state[1], _us_to_hours(right_us - left_us),
                                        asleep)
        return {
            'starts': starts, 'ends': ends, 'asleep': asleep_arr,
            'S': S_arr, 'd': d_arr, 'final_state': state,
        }

    def _traj_state_at_us(self, traj, rel_us):
        idx = int(np.searchsorted(traj['starts'], rel_us, side='right')) - 1
        if idx < 0:
            raise ValueError('instant precedes the trajectory anchor')
        hours = _us_to_hours(int(rel_us) - int(traj['starts'][idx]))
        return _advance_ump_scalar(float(traj['S'][idx]), float(traj['d'][idx]),
                                   hours, bool(traj['asleep'][idx]))

    def _debt_prefix_and_query(self, traj):
        starts = traj['starts'].astype(np.float64) / 1_000_000.0 / 3600.0
        ends = traj['ends'].astype(np.float64) / 1_000_000.0 / 3600.0
        d_arr = traj['d']
        asleep = traj['asleep']
        duration_h = ends - starts
        H_full = np.empty(len(starts), dtype=np.float64)
        wake = ~asleep
        if np.any(wake):
            u = duration_h[wake]
            H_full[wake] = u - (1.0 - d_arr[wake]) * _TAU_LA * (1.0 - np.exp(-u / _TAU_LA))
        if np.any(asleep):
            ds = d_arr[asleep]
            us = duration_h[asleep]
            clamped = ds <= _FLOOR
            safe_d = np.where(clamped, _FLOOR + 1e-9, ds)
            t_star = -_TAU_LA * np.log((_FLOOR - _ASYM) / (safe_d - _ASYM))
            first = _ASYM * us + (ds - _ASYM) * _TAU_LA * (1.0 - np.exp(-us / _TAU_LA))
            first_full = (_ASYM * t_star + (ds - _ASYM) * _TAU_LA
                          * (1.0 - np.exp(-t_star / _TAU_LA)))
            after = first_full + _FLOOR * (us - t_star)
            H_full[asleep] = np.where(clamped, _FLOOR * us,
                                      np.where(us <= t_star, first, after))
        prefix = np.empty(len(starts) + 1, dtype=np.float64)
        prefix[0] = 0.0
        np.cumsum(H_full, out=prefix[1:])

        def G(rel_us_array):
            t_h = np.asarray(rel_us_array, dtype=np.float64) / 1_000_000.0 / 3600.0
            idx = np.searchsorted(starts, t_h, side='right') - 1
            if np.any(idx < 0):
                raise ValueError('window precedes the trajectory anchor')
            u = t_h - starts[idx]
            seg_d = d_arr[idx]
            seg_asleep = asleep[idx]
            partial = np.empty(len(t_h), dtype=np.float64)
            wake_mask = ~seg_asleep
            if np.any(wake_mask):
                uw = u[wake_mask]
                partial[wake_mask] = uw - (1.0 - seg_d[wake_mask]) * _TAU_LA * (
                    1.0 - np.exp(-uw / _TAU_LA))
            if np.any(seg_asleep):
                us = u[seg_asleep]
                ds = seg_d[seg_asleep]
                clamped = ds <= _FLOOR
                safe_d = np.where(clamped, _FLOOR + 1e-9, ds)
                t_star = -_TAU_LA * np.log((_FLOOR - _ASYM) / (safe_d - _ASYM))
                first = _ASYM * us + (ds - _ASYM) * _TAU_LA * (1.0 - np.exp(-us / _TAU_LA))
                first_full = (_ASYM * t_star + (ds - _ASYM) * _TAU_LA
                              * (1.0 - np.exp(-t_star / _TAU_LA)))
                after = first_full + _FLOOR * (us - t_star)
                partial[seg_asleep] = np.where(clamped, _FLOOR * us,
                                               np.where(us <= t_star, first, after))
            return prefix[idx] + partial

        return G

    def _spontaneous_sleep_durations(self, S, d, onset_clock, phase_offset):
        """Scalar-core ``spontaneous_sleep_duration_hours`` (Eq 3, MODE_BPRIME)."""
        S = np.asarray(S, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)
        onset_clock = np.asarray(onset_clock, dtype=np.float64)
        phase_offset = np.asarray(phase_offset, dtype=np.float64)
        n_blocks = len(S)
        if n_blocks == 0:
            return np.empty(0, dtype=np.float64)
        grid = self._natural_grid
        result = np.full(n_blocks, np.nan, dtype=np.float64)
        exp = math.exp
        sin = math.sin
        tau_la = _TAU_LA
        tau_s = _TAU_S
        U = _U
        asym = _ASYM
        floor = _FLOOR
        phase = _PHI
        amp = HARMONIC_AMPLITUDES
        for index in range(n_blocks):
            S0 = float(S[index])
            d0 = float(d[index])
            clock0 = float(onset_clock[index])
            phase_off = float(phase_offset[index])
            clamped = d0 <= floor
            if clamped:
                L_floor = U * floor
            else:
                t_star = -tau_la * math.log((floor - asym) / (d0 - asym))
                S_star, _ = _sleep_branch_scalar(S0, d0, t_star)
                L_floor = U * floor
            L_inf = U * asym
            L_seg = U * d0
            clock_base = clock0 - CIRCADIAN_ORIGIN_HOURS + _PHI_SD + phase_off

            def gap(t):
                if clamped:
                    s_val = L_floor + (S0 - L_floor) * exp(-t / tau_s)
                elif t_star is not None and t > t_star:
                    s_val = L_floor + (S_star - L_floor) * exp(-(t - t_star) / tau_s)
                else:
                    e_la = exp(-t / tau_la)
                    e_s = exp(-t / tau_s)
                    L_t = L_inf + (L_seg - L_inf) * e_la
                    s_val = (L_t + (S0 - L_seg) * e_s
                             + (L_seg - L_inf) * _BRANCH_COEF * (e_la - e_s))
                tc = (clock_base + t) % 24.0
                theta = _TWO_PI * (tc + phase) / 24.0
                c_val = 0.0
                for i, a_i in enumerate(amp, 1):
                    c_val += a_i * sin(i * theta)
                return s_val - (_A_SD - _K_SD * c_val)

            if gap(0.0) <= 0.0:
                result[index] = 0.0
                continue
            found = False
            previous = 0.0
            for t in grid:
                t_float = float(t)
                if gap(t_float) <= 0.0:
                    lo = previous
                    hi = t_float
                    for _ in range(60):
                        mid = 0.5 * (lo + hi)
                        if gap(mid) <= 0.0:
                            hi = mid
                        else:
                            lo = mid
                    result[index] = hi
                    found = True
                    break
                previous = t_float
            if not found:
                result[index] = np.nan
        return result

    # -- public evaluation ---------------------------------------------------
    def evaluate(self, sleep_blocks, *, profile=False):
        blocks = [] if sleep_blocks is None else list(sleep_blocks)
        # Lightweight validation matching the public facade contract.
        raw_spans = []
        for block in blocks:
            if not isinstance(block, dict):
                raise ValueError('sleep_blocks must be a list of block dicts')
            block_id = block.get('id')
            if not isinstance(block_id, str) or not block_id.strip():
                raise ValueError('sleep block id must be a non-empty string')
            a, b = interval(block)
            a_us = _to_us(a, self.t0)
            b_us = _to_us(b, self.t0)
            if a < self.t0 or b > self.end:
                raise ValueError(
                    f"sleep block {block_id!r} lies outside the evaluation horizon "
                    f'[{a.isoformat()}, {b.isoformat()}]')
            raw_spans.append((a_us, b_us))
        ordered_spans = sorted(raw_spans)
        for (_, prev_end), (next_start, _) in zip(ordered_spans, ordered_spans[1:]):
            if prev_end > next_start:
                raise ValueError('sleep blocks must not overlap')

        # Forecast sleep (latency/early config; defaults are 0 minutes).
        latency_us = int(round(float(self.config['latency_minutes']) * 60.0 * _US_PER_SEC))
        early_us = int(round(float(self.config['early_minutes']) * 60.0 * _US_PER_SEC))
        forecast_sleeps_us = []
        for a_us, b_us in raw_spans:
            s_us = a_us + latency_us
            e_us = b_us - early_us
            if e_us > s_us:
                forecast_sleeps_us.append((s_us, e_us))

        # 1. Trace segments and rows.
        stage = {}
        mark = time.perf_counter()
        seg_left, seg_right, seg_asleep, seg_light, sleep_spans = \
            self._build_trace_segments(forecast_sleeps_us)
        row_us = self._row_times_for(seg_left)
        n_rows = len(row_us)
        seg_idx = np.searchsorted(seg_left, row_us, side='right') - 1
        np.maximum(seg_idx, 0, out=seg_idx)
        row_asleep = seg_asleep[seg_idx]
        row_light = seg_light[seg_idx]
        if profile:
            stage['segments_rows_ms'] = (time.perf_counter() - mark) * 1000.0

        # 2. Type-6D continuous trace forward pass: (x, xc, n) and trace (S, d, h).
        mark = time.perf_counter()
        x_arr, xc_arr, n_arr, seg_idx = self._integrate_circadian(
            row_us, seg_left, seg_right, seg_asleep, seg_light)
        if profile:
            stage['circadian_rk4_ms'] = (time.perf_counter() - mark) * 1000.0
        mark = time.perf_counter()
        S_trace, d_trace = self._annotate_ump_states(
            row_us, seg_idx, seg_left, seg_right, seg_asleep)
        clock_rows = (self._base_clock_hours if row_us is self._base_rows_us
                      else self._clock_hours(row_us))
        if profile:
            stage['annotate_ump_ms'] = (time.perf_counter() - mark) * 1000.0
        mark = time.perf_counter()
        phase_trace, _valid = self._phase_offsets(x_arr, xc_arr, clock_rows)
        if profile:
            stage['phase_orbit_ms'] = (time.perf_counter() - mark) * 1000.0
        mark = time.perf_counter()
        alertness_trace = _alertness_arrays(S_trace, clock_rows, phase_trace)
        if profile:
            stage['alertness_ms'] = (time.perf_counter() - mark) * 1000.0
        mark = time.perf_counter()
        if self.enable_sleep_inertia:
            h_arr = np.empty(n_rows, dtype=np.float64)
            h_arr[0] = 0.0
            if n_rows > 1:
                diff_us = np.diff(row_us)
                prev_asleep = row_asleep[:-1]
                changes = np.flatnonzero(
                    prev_asleep[1:] != prev_asleep[:-1]) + 1
                run_starts = [0] + changes.tolist() + [n_rows - 1]
                alert_list = alertness_trace.tolist()
                exp_sleep_unit = math.exp(-_NU / 60.0)
                for run_a, run_b in zip(run_starts, run_starts[1:]):
                    if run_b <= run_a:
                        continue
                    h_prev = float(h_arr[run_a])
                    if not bool(prev_asleep[run_a]):
                        dt_h = diff_us[run_a:run_b].astype(np.float64) \
                            / 1_000_000.0 / 3600.0
                        vals = h_prev * np.exp(-_NU * np.cumsum(dt_h))
                        h_arr[run_a + 1:run_b + 1] = vals
                    else:
                        for i in range(run_a, run_b):
                            dt_us_val = int(diff_us[i])
                            if dt_us_val == _US_PER_MIN:
                                decay = exp_sleep_unit
                            else:
                                decay = math.exp(
                                    -_NU * (dt_us_val / 1_000_000.0 / 3600.0))
                            equilibrium = _GAMMA * max(0.0, alert_list[i] - _P_F)
                            h_prev = equilibrium + (h_prev - equilibrium) * decay
                            h_arr[i + 1] = h_prev
            h_trace = h_arr
            RT_eff = alertness_trace + _XI_H * h_trace
        else:
            h_trace = np.zeros(n_rows, dtype=np.float64)
            RT_eff = alertness_trace.copy()
        if profile:
            stage['inertia_h_ms'] = (time.perf_counter() - mark) * 1000.0

        # Clip trace to [t0, t_end] as the original pipeline does.
        clip = int(np.searchsorted(row_us, 0, side='left'))
        trace_times_us = row_us[clip:]
        x_c = x_arr[clip:]
        xc_c = xc_arr[clip:]
        n_c = n_arr[clip:]
        S_c = S_trace[clip:]
        d_c = d_trace[clip:]
        h_c = h_trace[clip:]
        RT_c = RT_eff[clip:]
        alertness_c = alertness_trace[clip:]
        phase_c = phase_trace[clip:]
        asleep_c = row_asleep[clip:]
        light_c = row_light[clip:]

        # 3. Layer 2 trajectory (mask + raw candidate blocks) and exact debt curve.
        mark = time.perf_counter()
        traj = self._build_trajectory(raw_spans)
        G = self._debt_prefix_and_query(traj)
        window_us = 24 * _US_PER_HOUR
        d_bar = (G(self._grid_us) - G(self._grid_us - window_us)) / 24.0 \
            - D_MEAN_HABITUAL_BPRIME
        d_bar = np.where(np.abs(d_bar) < 1e-15, 0.0, d_bar)
        reserve_score = 100.0 * np.exp(-np.maximum(0.0, d_bar) / D_4H)
        final_state = self._traj_state_at_us(traj, self.end_us)
        d_instant_end = final_state[1] - D0
        if profile:
            stage['trajectory_reserve_ms'] = (time.perf_counter() - mark) * 1000.0

        # 4. Internal-phase CPD over complete 24 h internal days.
        mark = time.perf_counter()
        day_count = int(self.horizon_hours // 24.0)
        if day_count < 1:
            day_count = 1 if self.horizon_hours > 0.0 else 0
        times_s = trace_times_us.astype(np.float64) / 1_000_000.0
        next_times = np.empty_like(times_s)
        if len(times_s) > 1:
            next_times[:-1] = times_s[1:]
        next_times[-1] = self.horizon_hours * 3600.0
        cpd_x = []
        cpd_y = []
        cpd_vals = []
        previous_x = 0.0
        for day_index in range(day_count):
            cursor_s = day_index * 86400.0
            day_end_s = (day_index + 1) * 86400.0
            overlap = np.maximum(
                0.0, np.minimum(next_times, day_end_s) - np.maximum(times_s, cursor_s))
            weighted = float(np.sum(phase_c * (overlap / 3600.0)))
            x_i = weighted / 24.0
            y_i = x_i - previous_x
            cpd_x.append(x_i)
            cpd_y.append(y_i)
            cpd_vals.append(math.hypot(x_i, y_i))
            previous_x = x_i
        mean_cpd = sum(cpd_vals) / len(cpd_vals) if cpd_vals else 0.0
        max_cpd = max(cpd_vals) if cpd_vals else 0.0
        if profile:
            stage['cpd_ms'] = (time.perf_counter() - mark) * 1000.0

        # 5. Gate: trajectory/phase state + validity rules (no cliff_analysis).
        mark = time.perf_counter()
        gate_passed, gate_criteria, failure_codes, block_sol, block_natural, \
            block_planned, block_tracks = self._evaluate_gate(
                blocks, raw_spans, traj, trace_times_us, phase_c)
        if profile:
            stage['gate_ms'] = (time.perf_counter() - mark) * 1000.0

        # 6. Off-duty waking quality over M (non-duty, non-planned-sleep awake).
        mark = time.perf_counter()
        quality = self._evaluate_waking_quality(
            raw_spans, traj, trace_times_us, phase_c, h_c)
        if profile:
            stage['waking_quality_ms'] = (time.perf_counter() - mark) * 1000.0

        ev = FastEvaluation()
        ev.trace_times_us = trace_times_us
        ev.x = x_c
        ev.xc = xc_c
        ev.n = n_c
        ev.S_ms = S_c
        ev.d = d_c
        ev.h = h_c
        ev.RT_eff = RT_c
        ev.alertness_ms = alertness_c
        ev.phase_offset_hours = phase_c
        ev.asleep = asleep_c
        ev.light_lux = light_c
        ev.w_eff = quality['w_eff']
        ev.supra_exceedance_hours = quality['supra_exceedance_hours']
        ev.supra_auc_ms_hours = quality['supra_auc_ms_hours']
        ev.pvt_mean_rt_ms = quality['pvt_mean_rt_ms']
        ev.pvt_p95_rt_ms = quality['pvt_p95_rt_ms']
        ev.pvt_max_rt_ms = quality['pvt_max_rt_ms']
        ev.mean_reciprocal_rt_per_s = quality['mean_reciprocal_rt_per_s']
        ev.non_duty_awake_hours = quality['non_duty_awake_hours']
        ev.local_daytime_coverage_hours = quality['local_daytime_coverage_hours']
        ev.local_daytime_coverage_fraction = quality['local_daytime_coverage_fraction']
        ev.flexible_commitment_overlap_hours = quality['flexible_commitment_overlap_hours']
        ev.habit_deviation_hours = quality['habit_deviation_hours']
        ev.sample_starts_us = quality['sample_starts_us']
        ev.sample_ends_us = quality['sample_ends_us']
        ev.sample_rt_ms = quality['sample_rt_ms']
        ev.d_bar = d_bar
        ev.reserve_score = reserve_score
        ev.d_bar_end = float(d_bar[-1]) if len(d_bar) else 0.0
        ev.d_instant_end = float(d_instant_end)
        ev.cpd_x_hours = cpd_x
        ev.cpd_y_hours = cpd_y
        ev.cpd_hours = cpd_vals
        ev.mean_cpd_hours = mean_cpd
        ev.max_cpd_hours = max_cpd
        ev.gate_passed = gate_passed
        ev.gate_criteria = gate_criteria
        ev.block_failure_codes = failure_codes
        ev.block_sol_minutes = block_sol
        ev.block_spontaneous_hours = block_natural
        ev.block_planned_hours = block_planned
        ev.block_tracks = block_tracks
        ev.stage_timings_ms = stage if profile else None
        return ev

    # -- gate ----------------------------------------------------------------
    def _evaluate_gate(self, blocks, raw_spans, traj, trace_times_us, phase_c):
        n_blocks = len(blocks)
        criteria = {
            'hard_constraints': True,
            'sol_hard_gate': True,
            'sol_eq18_min_duration': True,
            'main_sleep_eq17_spontaneous': True,
            # Backward-compatible diagnostic keys: single-track gate no longer
            # rejects on SE >= 85% or a 15 min post-wake sleep buffer.
            'main_sleep_sleep_efficiency': True,
            'nap_inertia_buffer': True,
        }
        failure_codes = []
        sol_list = []
        natural_list = []
        planned_list = []
        tracks = []
        if n_blocks:
            starts = np.empty(n_blocks, dtype=np.int64)
            ends = np.empty(n_blocks, dtype=np.int64)
            onset_clocks = np.empty(n_blocks, dtype=np.float64)
            onset_S = np.empty(n_blocks, dtype=np.float64)
            onset_d = np.empty(n_blocks, dtype=np.float64)
            onset_phase = np.empty(n_blocks, dtype=np.float64)
            wake_clocks = np.empty(n_blocks, dtype=np.float64)
            plans = np.empty(n_blocks, dtype=np.float64)
            code_lists = []
            for index, (block, (a_us, b_us)) in enumerate(zip(blocks, raw_spans)):
                planned_hours = (b_us - a_us) / 1_000_000.0 / 3600.0
                plans[index] = planned_hours
                starts[index] = a_us
                ends[index] = b_us
                onset_clock = float(self._clock_hours(np.array([a_us]))[0])
                onset_clocks[index] = onset_clock
                onset_state = self._traj_state_at_us(traj, a_us)
                onset_S[index], onset_d[index] = onset_state
                # phase_track.at(start)
                p_index = int(np.searchsorted(trace_times_us, a_us, side='right')) - 1
                if p_index < 0:
                    p_index = 0
                onset_phase[index] = float(phase_c[p_index])
                # preceding awake segment & wake clock projection
                wake_start_us = a_us
                for seg_i in range(len(traj['starts'])):
                    if (not traj['asleep'][seg_i]
                            and int(traj['starts'][seg_i]) < int(a_us)
                            <= int(traj['ends'][seg_i])):
                        wake_start_us = int(traj['starts'][seg_i])
                offset_hours = self._offset_hours_at_us(a_us)
                wake_clock = float(self._utc_clock_hours(np.array([wake_start_us]))[0])
                wake_clocks[index] = (wake_clock + offset_hours) % 24.0
                code_lists.append([])
            # SOL and spontaneous duration in batch.
            tc = onset_clocks - CIRCADIAN_ORIGIN_HOURS + onset_phase
            alert_ms = onset_S + _KAPPA * _circadian_c_raw(tc)
            sols = _A_SL * np.exp(-_K_SL * alert_ms)
            naturals = self._spontaneous_sleep_durations(
                onset_S, onset_d, onset_clocks, onset_phase)
            sol_list = [float(v) for v in sols]
            natural_list = [None if math.isnan(float(v)) else float(v) for v in naturals]
            planned_list = [float(v) for v in plans]
            for index, (block, (a_us, b_us)) in enumerate(zip(blocks, raw_spans)):
                planned_hours = plans[index]
                sol_minutes = sols[index]
                natural = natural_list[index]
                planned_list[index] = planned_hours
                track = 'strategic_nap' if planned_hours <= NAP_MAX_HOURS else 'main_sleep'
                tracks.append(track)
                codes = code_lists[index]
                # Hard constraints
                for a, b in self.duty_us:
                    if max(a_us, a) < min(b_us, b):
                        codes.append('duty_overlap')
                        criteria['hard_constraints'] = False
                        break
                for a, b in self.fixed_us:
                    if max(a_us, a) < min(b_us, b):
                        codes.append('fixed_commitment_overlap')
                        criteria['hard_constraints'] = False
                        break
                if sol_minutes > SOL_HARD_GATE_MINUTES:
                    codes.append('sol_above_hard_gate')
                    criteria['sol_hard_gate'] = False
                if sol_minutes >= EQ18_SOL_MINUTES and planned_hours < EQ18_MIN_PLAN_HOURS:
                    codes.append('sol_eq18_min_duration')
                    criteria['sol_eq18_min_duration'] = False
                if (natural is not None
                        and planned_hours > natural + EQ17_ROUNDING_TOLERANCE_HOURS):
                    codes.append('eq17_planned_exceeds_spontaneous')
                    criteria['main_sleep_eq17_spontaneous'] = False
                failure_codes.append(tuple(dict.fromkeys(codes)))
        passed = all(criteria.values())
        return passed, criteria, failure_codes, sol_list, natural_list, planned_list, tracks

    # -- waking quality ------------------------------------------------------
    def _habit_deviation_hours(self, sleep_spans):
        if not self.habit_spans_us:
            return 0.0
        sleep_hours = sum((b - a) for a, b in sleep_spans) / 1_000_000.0 / 3600.0
        habit_hours = sum((b - a) for a, b in self.habit_spans_us) / 1_000_000.0 / 3600.0
        shared = _overlap_hours_between(sleep_spans, self.habit_spans_us)
        return max(0.0, sleep_hours + habit_hours - 2.0 * shared)

    def _evaluate_waking_quality(self, raw_spans, traj, trace_times_us, phase_c, h_c):
        sleep_spans = _merge_intervals_us(raw_spans)
        habit_deviation = self._habit_deviation_hours(sleep_spans)
        busy = _merge_intervals_us(self.duty_us + sleep_spans)
        awake = _subtract_intervals_us([(0, self.horizon_us)], busy)
        # Lattice pieces anchored at t0.
        step_s = self.grid_step_hours * 3600.0
        pieces_start_us = []
        pieces_end_us = []
        for start_us, end_us in awake:
            cursor_us = int(start_us)
            while cursor_us < end_us:
                elapsed_s = cursor_us / 1_000_000.0
                next_index = int(elapsed_s // step_s) + 1
                boundary_s = next_index * step_s
                boundary_us = int(round(boundary_s * 1_000_000.0))
                boundary_us = min(boundary_us, int(end_us))
                if boundary_us <= cursor_us:
                    boundary_us = int(end_us)
                pieces_start_us.append(cursor_us)
                pieces_end_us.append(boundary_us)
                cursor_us = boundary_us
        ps = np.asarray(pieces_start_us, dtype=np.int64)
        pe = np.asarray(pieces_end_us, dtype=np.int64)
        if len(ps) == 0:
            return {
                'w_eff': 0.0, 'supra_exceedance_hours': 0.0, 'supra_auc_ms_hours': 0.0,
                'pvt_mean_rt_ms': None, 'pvt_p95_rt_ms': None, 'pvt_max_rt_ms': None,
                'mean_reciprocal_rt_per_s': None, 'non_duty_awake_hours': 0.0,
                'local_daytime_coverage_hours': 0.0,
                'local_daytime_coverage_fraction': None,
                'flexible_commitment_overlap_hours': _overlap_hours_between(
                    sleep_spans, _merge_intervals_us(self.flexible_us)),
                'habit_deviation_hours': habit_deviation,
                'sample_starts_us': ps, 'sample_ends_us': pe,
                'sample_rt_ms': np.empty(0, dtype=np.float64),
            }
        duration_h = (pe - ps).astype(np.float64) / 1_000_000.0 / 3600.0
        mid_us = ps + ((pe - ps) // 2)
        # Trajectory state at each midpoint.
        seg_idx = np.searchsorted(traj['starts'], mid_us, side='right') - 1
        if np.any(seg_idx < 0):
            raise ValueError('waking sample precedes trajectory anchor')
        seg_u_h = ((mid_us - traj['starts'][seg_idx]).astype(np.float64)
                   / 1_000_000.0 / 3600.0)
        S_mid, _d_mid = _advance_ump_arrays(
            traj['S'][seg_idx], traj['d'][seg_idx], traj['asleep'][seg_idx], seg_u_h)
        # Phase/h track piecewise-constant reads (last row <= midpoint).
        p_index = np.searchsorted(trace_times_us, mid_us, side='right') - 1
        p_index = np.maximum(p_index, 0)
        phase_mid = phase_c[p_index]
        h_mid = h_c[p_index]
        clock_mid = self._clock_hours(mid_us)
        alert_mid = _alertness_arrays(S_mid, clock_mid, phase_mid)
        if self.enable_sleep_inertia:
            rt = alert_mid + _XI_H * h_mid
        else:
            rt = alert_mid
        total_hours = float(np.sum(duration_h))
        weighted_rt = float(np.sum(duration_h * rt))
        weighted_rec = float(np.sum(duration_h * 1000.0 / rt))
        exceed_mask = rt > PVT_IMPAIRMENT_RT_MS
        exceedance_hours = float(np.sum(duration_h[exceed_mask]))
        auc = float(np.sum(duration_h[exceed_mask] * (rt[exceed_mask] - PVT_IMPAIRMENT_RT_MS)))
        ordered = np.sort(rt)
        if len(ordered):
            rank = 0.95 * (len(ordered) - 1)
            low = int(rank)
            high = min(low + 1, len(ordered) - 1)
            p95 = float(ordered[low] + (ordered[high] - ordered[low]) * (rank - low))
            max_rt = float(ordered[-1])
        else:
            p95 = None
            max_rt = None
        # Daytime overlap per piece.
        ps_s = ps.astype(np.float64) / 1_000_000.0
        pe_s = pe.astype(np.float64) / 1_000_000.0
        daytime_piece_hours = np.zeros(len(ps), dtype=np.float64)
        for d_start, d_end in self.daytime_us:
            d_start_s = d_start / 1_000_000.0
            d_end_s = d_end / 1_000_000.0
            overlap_s = np.maximum(0.0, np.minimum(pe_s, d_end_s) - np.maximum(ps_s, d_start_s))
            daytime_piece_hours += overlap_s / 3600.0
        weight = np.minimum(1.0, np.maximum(
            0.0, (PVT_IMPAIRMENT_RT_MS - rt) / (PVT_IMPAIRMENT_RT_MS - RT_RESTED_MS)))
        w_eff = float(np.sum(daytime_piece_hours * weight))
        daytime_hours = sum((b - a) / 1_000_000.0 / 3600.0 for a, b in self.daytime_us)
        covered_daytime = _overlap_hours_between(awake, self.daytime_us)
        flexible_overlap = _overlap_hours_between(
            sleep_spans, _merge_intervals_us(self.flexible_us))
        return {
            'w_eff': w_eff,
            'supra_exceedance_hours': exceedance_hours,
            'supra_auc_ms_hours': auc,
            'pvt_mean_rt_ms': weighted_rt / total_hours if total_hours > 0 else None,
            'pvt_p95_rt_ms': p95,
            'pvt_max_rt_ms': max_rt,
            'mean_reciprocal_rt_per_s': weighted_rec / total_hours if total_hours > 0 else None,
            'non_duty_awake_hours': total_hours,
            'local_daytime_coverage_hours': covered_daytime,
            'local_daytime_coverage_fraction': (covered_daytime / daytime_hours
                                                if daytime_hours > 0 else None),
            'flexible_commitment_overlap_hours': flexible_overlap,
            'habit_deviation_hours': habit_deviation,
            'sample_starts_us': ps,
            'sample_ends_us': pe,
            'sample_rt_ms': rt,
        }
