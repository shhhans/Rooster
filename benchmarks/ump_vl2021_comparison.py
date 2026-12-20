"""Plan B' verification and Vital-Lopez (2021) behavior benchmarks.

Run from the repository root with the 205agent interpreter:
    python -m benchmarks.ump_vl2021_comparison

This benchmark contrasts the Route 1 default UMP kernel mode (plan B': the
07:00-wake fixed-point sleep-debt asymptote, Issue #13 closed form, with the
protective floor) against the paper-verbatim Eq (S5) asymptote of -2 over
long horizons, and produces the Vital-Lopez (2021) SOL / spontaneous-duration
/ bifurcation curves for the calibration persona (habitual 23:00-06:00 sleep,
7 h/night). All quantities are model calculations, not clinical measurements.
"""
from time import perf_counter
import json
import math

from app.sleep_model.ump import (BIFURCATION_LONG_HOURS, CIRCADIAN_ORIGIN_HOURS,
                                 D0, D_MEAN_HABITUAL_BPRIME, D_SLEEP_ASYMPTOTE_BPRIME,
                                 D_SLEEP_ASYMPTOTE_PAPER, HABITUAL_SLEEP_HOURS,
                                 HABITUAL_WAKE_HOURS, MODE_BPRIME, MODE_PAPER,
                                 SLEEP_DEBT_FLOOR, UMP_PARAMETERS, advance_ump,
                                 cliff_analysis, circadian_process, initial_ump_state,
                                 sleep_latency_minutes, sleep_termination_threshold_ms,
                                 spontaneous_sleep_duration_hours)

WAKE_HOURS, SLEEP_HOURS = HABITUAL_WAKE_HOURS, HABITUAL_SLEEP_HOURS
PERSONA_WAKE_HOURS, PERSONA_SLEEP_HOURS = 17.0, 7.0


def _cycle(wake_hours, sleep_hours, mode, state):
    state = advance_ump(state, wake_hours, asleep=False, mode=mode)
    return advance_ump(state, sleep_hours, asleep=True, mode=mode)


def _cycle_mean(state, wake_hours, sleep_hours, mode):
    """Exact 24 h cycle mean of d from the closed-form segment integrals."""
    tau = UMP_PARAMETERS['tau_la']
    d_wake_start = state[1]
    d_bed = advance_ump(state, wake_hours, asleep=False, mode=mode)[1]
    asymptote = D_SLEEP_ASYMPTOTE_BPRIME if mode == MODE_BPRIME else D_SLEEP_ASYMPTOTE_PAPER
    wake_integral = wake_hours - (1.0 - d_wake_start) * tau * (1.0 - math.exp(-wake_hours / tau))
    sleep_integral = sleep_hours * asymptote + (d_bed - asymptote) * tau * (1.0 - math.exp(-sleep_hours / tau))
    return (wake_integral + sleep_integral) / (wake_hours + sleep_hours)


def _long_run(mode, days=60, wake_hours=WAKE_HOURS, sleep_hours=SLEEP_HOURS):
    """Iterate the daily cycle and record per-day sleep-end states."""
    state = initial_ump_state()
    daily = []
    started = perf_counter()
    for _ in range(days):
        state = _cycle(wake_hours, sleep_hours, mode, state)
        daily.append(state)
    elapsed_ms = (perf_counter() - started) * 1000.0
    return state, daily, elapsed_ms


def drift_block():
    output = {}
    for mode in (MODE_BPRIME, MODE_PAPER):
        state, daily, elapsed_ms = _long_run(mode)
        day10, day30 = daily[9], daily[29]
        # Converged-start run: initialize on the analytic daily-cycle fixed
        # point, then replay 30 days to demonstrate the zero-drift steady state.
        converged = initial_ump_state()
        for _ in range(600):
            converged = _cycle(WAKE_HOURS, SLEEP_HOURS, mode, converged)
        cursor = converged
        converged_daily = []
        for _ in range(30):
            cursor = _cycle(WAKE_HOURS, SLEEP_HOURS, mode, cursor)
            converged_daily.append(cursor)
        output[mode] = {
            'asymptote': D_SLEEP_ASYMPTOTE_BPRIME if mode == MODE_BPRIME else D_SLEEP_ASYMPTOTE_PAPER,
            'cycle_mean_d': _cycle_mean(state, WAKE_HOURS, SLEEP_HOURS, mode),
            'expected_cycle_mean_d': (D_MEAN_HABITUAL_BPRIME if mode == MODE_BPRIME else 0.0),
            'sleep_end_d_day10': day10[1], 'sleep_end_d_day30': day30[1],
            'day10_to_day30_drift_d': abs(day30[1] - day10[1]),
            'sleep_end_S_ms_day10': day10[0], 'sleep_end_S_ms_day30': day30[0],
            'wake_start_S_ms_day30': advance_ump(daily[29], WAKE_HOURS, asleep=False, mode=mode)[0],
            'replay_ms_60_days': elapsed_ms,
            'converged_start_30d_bitwise_stable': all(step == converged for step in converged_daily),
            'converged_start_day10_equals_day30': converged_daily[9] == converged_daily[29],
            'converged_start_30d_returns_to_start': cursor == converged,
        }
    output['interpretation'] = (
        "plan B' pins the 16w/8s fixed point's 07:00 wake state exactly on "
        "d0 = L0/U = 140/497 (the chosen post-sleep reference): "
        "from the converged fixed point, 30 days of 16w/8s cycles return the "
        "state bitwise (zero drift from day 10 to day 30), and runs from the "
        "well-rested prior converge onto it; the paper Eq (S5) asymptote of -2 "
        "pins the cycle mean on 0 and collapses S toward unphysical levels")
    return output


def floor_block():
    state = initial_ump_state()
    minimum_d = float('inf')
    minimum_S = float('inf')
    for _ in range(30):
        state = advance_ump(state, 12.0, asleep=False, mode=MODE_BPRIME)
        state = advance_ump(state, 12.0, asleep=True, mode=MODE_BPRIME)
        minimum_d = min(minimum_d, state[1])
        minimum_S = min(minimum_S, state[0])
    normal = initial_ump_state()
    normal_minimum_d = float('inf')
    for _ in range(30):
        normal = advance_ump(normal, WAKE_HOURS, asleep=False, mode=MODE_BPRIME)
        normal = advance_ump(normal, SLEEP_HOURS, asleep=True, mode=MODE_BPRIME)
        normal_minimum_d = min(normal_minimum_d, normal[1])
    return {'twelve_hour_nights_30d': {'min_debt': minimum_d, 'min_S_ms': minimum_S,
                                       'floor': SLEEP_DEBT_FLOOR,
                                       'floor_engaged': bool(minimum_d <= SLEEP_DEBT_FLOOR + 1e-12)},
            'eight_hour_nights_30d': {'min_debt': normal_minimum_d,
                                      'floor_engaged': bool(normal_minimum_d <= SLEEP_DEBT_FLOOR + 1e-12)}}


def _persona_wake_state():
    state = initial_ump_state()
    for _ in range(400):
        state = _cycle(PERSONA_WAKE_HOURS, PERSONA_SLEEP_HOURS, MODE_BPRIME, state)
    return state


def _persona_state_at(wake_state, clock):
    if 6.0 <= clock < 23.0:
        return advance_ump(wake_state, clock - 6.0, asleep=False, mode=MODE_BPRIME)
    slept = (clock - 23.0) % 24.0
    state = advance_ump(wake_state, PERSONA_WAKE_HOURS, asleep=False, mode=MODE_BPRIME)
    if slept > 0.0:
        state = advance_ump(state, slept, asleep=True, mode=MODE_BPRIME)
    return state


def _circadian_anchor_hours(step=0.005):
    """Eq (S2)/Eq (3) anchor hours computed from the kernel, not hand-copied.

    Scans a uniform local-hour grid for the circadian-process maximum (worst
    alertness), minimum (wake-maintenance zone) and the Eq (3) termination
    threshold zenith, so the benchmark's anchor block cannot drift from the
    equations it documents."""
    hours = [i * step for i in range(int(24.0 / step) + 1)]
    circadian = [(circadian_process(hour - CIRCADIAN_ORIGIN_HOURS), hour) for hour in hours]
    threshold = [(sleep_termination_threshold_ms(hour), hour) for hour in hours]
    return {'origin_hours': CIRCADIAN_ORIGIN_HOURS,
            'circadian_maximum_local_hour': round(max(circadian)[1], 2),
            'circadian_minimum_local_hour': round(min(circadian)[1], 2),
            'termination_threshold_zenith_local_hour': round(max(threshold)[1], 2)}


def behavior_block():
    wake_state = _persona_wake_state()
    sol = {}
    for hour in (4.0, 5.0, 10.0, 15.0, 17.0, 18.0, 20.0, 21.0, 23.0, 2.0):
        # Awake-person probe: stay awake from the 06:00 habitual wake.
        state = advance_ump(wake_state, (hour - 6.0) % 24.0, asleep=False, mode=MODE_BPRIME)
        sol['%02d:00' % int(hour)] = round(sleep_latency_minutes(
            state, clock_hours=hour), 2)
    durations = {}
    for hour in (15.0, 15.5, 16.0, 16.5, 17.0, 18.0, 21.0, 23.0, 1.0):
        state = _persona_state_at(wake_state, hour)
        duration = spontaneous_sleep_duration_hours(state, onset_clock_hours=hour,
                                                    mode=MODE_BPRIME)
        durations['%02d:00' % int(hour) if float(hour).is_integer() else '%02d:%02d' % (int(hour), int(round((hour % 1) * 60)))] = (
            None if duration is None else round(duration, 3))
    cliff = cliff_analysis(_persona_state_at(wake_state, 6.0), state_clock_hours=6.0,
                           planned_onset_clock_hours=15.0, mode=MODE_BPRIME)
    phase = {'max_abs_latency_shift_error_minutes': 0.0}
    state = advance_ump(wake_state, 17.0, asleep=False, mode=MODE_BPRIME)
    for hour in (10.0, 15.5, 20.0, 23.0):
        shifted = sleep_latency_minutes(state, clock_hours=hour, phase_offset_hours=6.0)
        plain = sleep_latency_minutes(state, clock_hours=hour + 6.0)
        phase['max_abs_latency_shift_error_minutes'] = max(
            phase['max_abs_latency_shift_error_minutes'], abs(shifted - plain))
    return {'persona': 'habitual 23:00-06:00 (7 h/night) at the plan-B-prime cycle fixed point',
            'sol_minutes_by_local_hour_awake_since_06': sol,
            'spontaneous_duration_hours_by_onset': durations,
            'bifurcation': {'long_threshold_hours': BIFURCATION_LONG_HOURS,
                            'critical_onset_clock_hours': round(cliff['critical_onset_clock_hours'], 4),
                            'cliff_side_at_15_00': cliff['cliff_side']},
            'phase_shift_delta_phi_plus6': phase,
            'circadian_anchor': _circadian_anchor_hours()}


def run():
    return {'parameters': UMP_PARAMETERS, 'd0': D0,
            'plan_b_prime_asymptote': D_SLEEP_ASYMPTOTE_BPRIME,
            'plan_b_prime_24h_cycle_mean': D_MEAN_HABITUAL_BPRIME,
            'paper_asymptote': D_SLEEP_ASYMPTOTE_PAPER,
            'sleep_debt_floor': SLEEP_DEBT_FLOOR,
            'drift': drift_block(), 'floor': floor_block(), 'behavior': behavior_block()}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
