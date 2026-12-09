"""Reproducible population-model comparison, using synthetic light and sleep.

Run from the repository root with the 205agent interpreter:
    python -m benchmarks.physiology_comparison

The oscillator projection is C_sleep=(1-x/sqrt(x*x+xc*xc))/2; C_sleep=1 at
the modeled x minimum. This alignment is a modeling assumption, not a
clinically calibrated phase conversion. PR07 uses C_wake=1-C_sleep in the
paper variant and 2*(1-C_sleep) in the BIOMD sensitivity variant. The
Breslow trajectory is endogenous only. Its synthesis crossing and the
Forger CBTmin-minus-seven-hour proxy are modeled quantities, not measured DLMO.
PR07 is autonomous and cannot replay prescribed sleep without extra forcing.
"""
from time import perf_counter
import json
import math

import numpy as np
from scipy.signal import find_peaks

from app.sleep_model import circadian, melatonin
from app.sleep_model.contracts import physiological_configuration
from app.sleep_model.literature import (dbb84_advance, dbb84_feasibility,
                                        pr07_feasibility, simulate_dbb84,
                                        simulate_pr07)


def run():
    total_hours = 45 * 24
    switch = 35 * 24
    hours = np.arange(total_hours + 1, dtype=float)
    light = [250.0 if 7 <= (h + (6 if h >= switch else 0)) % 24 < 23 else 0.0
             for h in range(total_hours)]
    oscillator = np.array([.5, .5, .5])
    forger = []
    config = physiological_configuration()
    start = perf_counter()
    for lux in light:
        forger.append(oscillator.copy())
        oscillator, _ = circadian.integrate(oscillator, 1, lux, config)
    forger.append(oscillator.copy())
    forger = np.asarray(forger)
    forger_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    breslow = np.asarray(melatonin.integrate(hours, light, melatonin.DEFAULT_INITIAL_STATE,
                                              melatonin.melatonin_configuration()))
    breslow_ms = (perf_counter() - start) * 1000

    def phase(data):
        return (1 - data[:, 0] / np.hypot(data[:, 0], data[:, 1])) / 2

    def marker_summary(data):
        peaks, _ = find_peaks(-data[:, 0], distance=20)
        baseline = peaks[peaks < switch]
        shifted = peaks[peaks >= switch]
        return {'baseline_cbtmin_hour_utc': int(baseline[-1] % 24),
                'baseline_period_hours': int(baseline[-1] - baseline[-2]),
                'cbtmin_proxy_sequence_after_east6': [int(t % 24) for t in shifted[:10]],
                'final_shift_hours': int((int(shifted[-1] % 24) - int(baseline[-1] % 24) + 12) % 24 - 12)}

    output = {'scenario': '35 days LD 16:8, then six-hour eastward light shift for 10 days',
              'forger': marker_summary(forger), 'breslow': marker_summary(breslow),
              'limitations': ['Breslow is endogenous only; no oral dose or direct sleep effect',
                              'CBTmin projection and Forger DLMO proxy are not measured phase markers',
                              'PR07 is autonomous and does not replay forced wake or sleep']}
    output['forger']['dlmo_proxy_hour_utc'] = (output['forger']['baseline_cbtmin_hour_utc'] - 7) % 24
    mconfig = melatonin.melatonin_configuration()
    synthesis = [melatonin.synthesis_active(melatonin.phase(row[0], row[1]), mconfig)
                 for row in breslow]
    onsets = [i for i in range(1, switch) if synthesis[i] and not synthesis[i - 1]]
    output['breslow']['modeled_synthesis_onset_hour_utc'] = int(onsets[-1] % 24) if onsets else None
    output['phase_runtime_ms'] = {'forger': forger_ms, 'breslow': breslow_ms}

    # Maintain the same sleep schedule for both oscillators and model A.
    asleep = [h % 24 >= 23 or h % 24 < 7 for h in range(total_hours)]
    result = {}
    for name, data in [('forger', forger), ('breslow', breslow)]:
        c = phase(data)
        angles = np.arctan2(-data[:, 1], data[:, 0])
        start = perf_counter()
        dbb = simulate_dbb84(hours, c, asleep, initial_pressure=.2, phase_angles=angles, variant='ba99_revised')
        dbb_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        pr = np.asarray(simulate_pr07(hours, 1 - c, (-8., 1., 12.)))
        pr_ms = (perf_counter() - start) * 1000
        pr_sleep = pr[:, 0] > pr[:, 1]
        pr_onsets = [i for i in range(1, switch) if pr_sleep[i] and not pr_sleep[i - 1]]
        day_start = 30 * 24
        start = perf_counter()
        simulate_dbb84(hours[day_start:day_start+25], c[day_start:day_start+25],
                       asleep[day_start:day_start+24], initial_pressure=dbb[day_start]['pressure'])
        dbb_day_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        simulate_pr07(hours[day_start:day_start+25], (1-c)[day_start:day_start+25], pr[day_start])
        pr_day_ms = (perf_counter() - start) * 1000
        evening = 33 * 24 + 22
        night = 34 * 24 + 5
        # At night, keep the prior evening's awake state to evaluate an onset
        # attempt; this is a different sleep history and is reported as such.
        night_s = dbb84_advance(dbb[evening]['pressure'], night-evening, asleep=False)
        fine = np.asarray(simulate_pr07(hours[-25:], (1-c)[-25:], pr[-25], rtol=1e-9, atol=1e-11))
        extended = np.asarray(simulate_pr07([0, 240], [1, 1], (-8., 1., 12.)))
        base = 32 * 24 + 23
        deprived = dbb84_advance(dbb[base]['pressure'], 24, asleep=False)
        recovery = dbb84_advance(deprived, 8, asleep=True)
        result[name] = {
            'waveforms_at_21': {variant: dbb84_feasibility(dbb[33*24+21]['pressure'], c[33*24+21], phase_rad=angles[33*24+21], variant=variant)
                                for variant in ('dbb84_original', 'ba99_revised')},
            'revised_thresholds': {str(hour): dbb84_feasibility(dbb[33*24+hour]['pressure'], c[33*24+hour], phase_rad=angles[33*24+hour], variant='ba99_revised')['upper_threshold'] for hour in (5,12,21,22)},
            'pr_variants': {},
            'autonomous_sleep_onsets_utc': [int(h % 24) for h in pr_onsets[-3:]],
            'autonomous_sleep_period_hours': int(pr_onsets[-1] - pr_onsets[-2]) if len(pr_onsets) > 1 else None,
            'autonomous_h_nM_at_22_and_05': [float(pr[evening, 2]), float(pr[night, 2])],
            'wmz': {'hour_utc': 22, 'dbb': dbb84_feasibility(dbb[evening]['pressure'], c[evening], phase_rad=angles[evening], variant='ba99_revised'),
                    'pr07': pr07_feasibility(pr[evening, 2], 1-c[evening])},
            'night': {'hour_utc': 5, 'dbb_after_extended_wake': dbb84_feasibility(night_s, c[night], phase_rad=angles[night], variant='ba99_revised'),
                      'pr07_autonomous': pr07_feasibility(pr[night, 2], 1-c[night])},
            'deprivation': {'dbb_baseline_pressure': dbb[base]['pressure'],
                            'dbb_after_24h_additional_wake': deprived,
                            'dbb_baseline_onset_margin': dbb84_feasibility(dbb[base]['pressure'], c[base], phase_rad=angles[base], variant='ba99_revised')['onset_margin'],
                            'dbb_deprived_onset_margin': dbb84_feasibility(deprived, c[base + 24], phase_rad=angles[base + 24], variant='ba99_revised')['onset_margin'],
                            'dbb_after_8h_recovery': recovery,
                            'pr07': 'forced deprivation not supported'},
            'stability': {'pr07_all_finite': bool(np.isfinite(pr).all()),
                          'pr07_constant_drive_240h_finite': bool(np.isfinite(extended).all()),
                          'pr07_24h_tolerance_max_abs': float(np.max(np.abs(fine-pr[-25:]))),
                          'dbb_extreme_240h_wake': dbb84_advance(.5, 240, asleep=False)},
            'simulation_ms_45_days': {'dbb84': dbb_ms, 'pr07': pr_ms},
            'simulation_ms_one_day': {'dbb84': dbb_day_ms, 'pr07': pr_day_ms}}
        for variant, scale in [('pr07_paper_0_1', 1), ('pr07_biomd917_0_2', 2)]:
            states = np.asarray(simulate_pr07(hours, scale*(1-c), (-8., 1., 12.), variant=variant))
            sleeping = states[:, 0] > states[:, 1]
            onsets = [i for i in range(1, switch) if sleeping[i] and not sleeping[i-1]]
            segment = states[switch-24:switch]
            result[name]['pr_variants'][variant] = {
                'onset_hours_utc': [int(x % 24) for x in onsets[-3:]],
                'sleep_hours': int(sum(sleeping[switch-24:switch])),
                'homeostat_range_nM': [float(segment[:, 2].min()), float(segment[:, 2].max())],
                'ma_rate_range_hz': [float(v) for v in (100/(1+np.exp(-(segment[:, 1]-10)/3))).reshape(-1)[[np.argmin(segment[:, 1]), np.argmax(segment[:, 1])]]],
                'finite': bool(np.isfinite(states).all())}
    output['models'] = result
    return output


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
