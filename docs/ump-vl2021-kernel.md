# Route 1 Layer 1 kernel: UMP + Vital-Lopez (2021)

Status: implemented (Route 1, decided spec). This document records the exact
equations, the two deliberate deviations from the printed supplementary
material, the circadian phase anchoring, and the soft-feasibility contract.

All outputs are model calculations, not clinical fatigue or fitness judgments.
No oral melatonin dose (`H3`) is modeled in this round.

## 1. Sources

- **UMP equations and Table S2 parameters**: Ramakrishnan, Wesensten, Balkin &
  Reifman (2016b), *Sleep* 39(1):249-262, as republished in Table S1-S2 of the
  supplementary material to **Vital-Lopez, Balkin & Reifman (2021), "Models for
  predicting sleep latency and sleep duration", *SLEEP* 44(5):zsaa263**.
- **Eq (2) SOL and Eq (3) spontaneous sleep duration**: Vital-Lopez et al.
  (2021), same supplement (`zsaa263_suppl_supplementary_materials_1.docx`).
- The reference PDF/docx files live in the untracked main-repository checkout
  only; nothing from them is committed here.

Implementation: `app/sleep_model/ump.py`, re-exported through the unified
literature contract `app/sleep_model/literature.py` and the public
`app.sleep_model.api` surface.

## 2. Published equations (Table S1)

| Eq | Form |
|----|------|
| (S1)/(1) | `P(t) = S(t) + kappa*C(t)`, kappa = 75 ms |
| (S2) | `C(t) = sum_{i=1..5} a_i * sin(i * 2*pi * (t + phi) / 24)`, `a = (0.97, 0.22, 0.07, 0.03, 0.001)`, `phi = 2.5 h` |
| (S3) wake | `S(t) = U - (U - S0) * exp(-t/tau_w)` |
| (S3) sleep | `S(t) = L(t) + (S0 - L0) * e^(-t/tau_s) + (L0 + 2U) * tau_s/(tau_la - tau_s) * (e^(-t/tau_la) - e^(-t/tau_s))` |
| (S4) | `L(t) = U * d(t)` |
| (S5) wake | `d(t) = 1 - (1 - L0/U) * e^(-t/tau_la)` |
| (S5) sleep | `d(t) = -2 + (2 + L0/U) * e^(-t/tau_la)` |
| (2) | `SL(t) = A_sl * exp(-k_sl * P(t))`, `A_sl = 272.4 min`, `k_sl = 0.012 /ms` |
| (3) | `T(t) = A_sd - kappa_sd * C(t_circ + phi_sd)`, `A_sd = 211.6 ms`, `kappa_sd = 41.2 ms`, `phi_sd = 2.0 h` |

Table S2 constants: `U = 497 ms`, `tau_w = 23.0 h`, `tau_s = 4.0 h`,
`S0 = 176 ms`, `kappa = 75 ms`, `phi = 2.5 h`, `tau_la = 7.0 d = 168 h`,
`L0 = 140 ms`; `d0 = L0/U = 140/497 ≈ 0.28169014`.

Documented calibration anchors reproduced by the wake branch (verified in
`tests/test_ump_vl2021_kernel.py`): S = 350 ms @ 18 h wake, ≈ 417 ms @ 32 h
wake, sleep debt 0.41 @ 32 h, 0.46 @ 48 h.

## 3. Deviation 1 — Eq (S3) sleep-branch docx misprint (fixed)

The supplementary docx prints the second sleep-branch term as
`(S0 - L0) * e^(-t/tau_LA)`. The exact analytic solution of the underlying ODE
pair (`dS/dt = (L - S)/tau_s`, `dL/dt = (L_inf - L)/tau_la`) carries
`e^(-t/tau_S)` on that term; the third-term coefficient group
`(L0 + 2U) * tau_s/(tau_la - tau_s) * (e^(-t/tau_LA) - e^(-t/tau_S))` is
unaffected. The kernel implements the exact ODE solution and
`tests/test_ump_vl2021_kernel.py::test_sleep_branch_exact_solution_matches_ode_integration`
verifies it against independent RK4 integration (agreement ≲ 1e-7 ms over
12 h). Piecewise stepping with arbitrary splits matches a single analytic step
to floating precision (`test_segmented_steps_match_single_analytic_step`).

## 4. Deviation 2 — Plan B' anti-drift asymptote (decided)

Eq (S5) drives the sleep debt toward `-2` during sleep. At any daily-cycle
fixed point the net debt change vanishes, so the exact 24 h cycle mean of `d`
is `(W*1 + S*D)/24` for wake `W` and sleep `S` hours. The paper value
`D = -2` pins the 16w/8s cycle mean on exactly `0`, far below the calibrated
well-rested level `d0 = 0.2817`: long-horizon simulation drifts away from the
initial state and `S`, `L`, `P` collapse (paper-mode benchmark: sleep-end
`S ≈ 29 ms` after 60 days, `d ≈ -0.048`).

**Plan B' (Hans, decided)**: replace the sleep-branch asymptote with the
analytic value

```
d_sleep = 3*d0 - 2 = 3*140/497 - 2 ≈ -1.15492958
```

because `(16*1 + 8*(3*d0 - 2))/24 = d0` exactly: the 16 h-wake / 8 h-sleep
cycle mean lands precisely on the well-rested `d0`, the cycle-mean of `L`
lands on `L0 = 140 ms`, and 30 days of 8 h/night cycles from the converged
fixed point return the state bitwise (zero drift, days 10-30). Runs from the
well-rested prior converge onto the same fixed point (per-cycle contraction
`e^(-24/tau_la) ≈ 0.867`).

The paper-verbatim asymptote (`-2`, no floor) remains available as
`mode='paper'` for benchmark comparison (`benchmarks/ump_vl2021_comparison.py`).

### Protective sleep-debt floor

`SLEEP_DEBT_FLOOR = ((24 - 8.9) + 8.9 * d_sleep) / 24 ≈ 0.20088` is the exact
24 h cycle-mean debt of a hypothetical 8.9 h/night sleeper under plan B'. The
floor clamps `d` (hence `L = U*d`) during sleep with an exact seam split
(analytic advance to the crossing time, then constant `L`), so extended
multi-day hypersomnia cannot drive `L/S/P` below a physically reasonable
level (`min S = 110.3 ms` after 30 days of 12 h/night). It never engages in
the 8 h/night steady state (debt oscillates in [0.247, 0.316]) and does not
affect normal recovery responses.

## 5. Circadian phase anchoring and delta_phi injection

The kernel evaluates every circadian quantity at

```
t_circ = local_hours_since_midnight - CIRCADIAN_ORIGIN_HOURS + delta_phi(t)
```

with `CIRCADIAN_ORIGIN_HOURS = 2.0`. With `delta_phi = 0` the kernel is the
verbatim Vital-Lopez (2021) model under the documented nominal anchor, chosen
so the published 24 h behavior reproduces the paper's phase direction:

- Eq (S2) maximum (worst alertness, shortest SOL) at ~03:30 local;
- Eq (S2) minimum (wake-maintenance zone, longest SOL) at ~19:30 local;
- Eq (3) termination-threshold evening zenith at ~17:30 local, producing the
  published 15:00 -> 17:00 short-nap/long-sleep bifurcation.

`delta_phi(t)` (hours) is injected from the existing Forger99 / endogenous
Breslow13 engines via
`circadian_phase_offset_hours(x, xc, at_utc, home_timezone=...)`: the body
clock lead/lag of the oscillator's instantaneous phase
(`atan2(-xc, x) = pi` at the modeled CBT minimum) against the nominal
`NOMINAL_CBTMIN_LOCAL_HOUR = 3.5` anchor. Cross-timezone / photopic shifts
therefore translate the UMP's `C(t_circ)` and the Eq (3) threshold `T` in
lock-step; with `delta_phi = 0` the model is bit-identical to the paper
configuration.

## 6. Behavioral anchors (calibration persona)

The Vital-Lopez (2021) validation population is young adults with habitual
sleep <= 8 h/night carrying sleep debt >= habitual. The documented persona is
the **7 h/night habitual sleeper (23:00-06:00) at its plan-B' cycle fixed
point**. Measured values (`benchmarks/ump_vl2021_comparison.py`):

| Quantity | Value |
|----------|-------|
| 23:00 spontaneous duration | 8.46 h (spec: ~7-8.5 h) |
| 15:00 spontaneous duration | 2.14 h (short nap ending ~17:00) |
| 17:00 spontaneous duration | 9.92 h (long sleep) |
| Bifurcation onset (short->long, 6 h boundary) | 16.55 local |
| SOL 04:00 / 05:00 (awake persona) | 1.07 / 1.06 min (daily minimum) |
| SOL 17:00 / 18:00 (evening WMZ plateau) | 12.66 / 12.47 min |
| SOL 23:00 | 4.41 min |
| Alertness P peak (awake persona) | 04:30-05:00 local |
| SOL shift error at delta_phi = +6 h | 0.0 min |

## 7. Soft-feasibility contract

New fields only; all legacy fields keep their semantics.

- `app/sleep_model/sleep_forecast.py::sleep_expectation` — one planned block:
  `sleep_latency_minutes` (Eq 2), `latency_band` ('facilitated' <= 5 min,
  'neutral' <= 15, 'resisted' > 15), `soft_score = 1/(1 + SOL/10)`,
  `spontaneous_sleep_duration_hours` (Eq 3), `planned_hours`,
  `truncation_deficit_hours` (planned window longer than the natural sleep),
  `lost_natural_sleep_hours` (duty truncation of a longer spontaneous sleep),
  `critical_onset_clock_hours` / `cliff_margin_hours` / `cliff_side`
  (bifurcation distance and side; `None` when no long-sleep onset exists in
  the search window).
- `app/planning/sleep_feasibility.py::assess_soft_feasibility` — ordered
  proposals; the UMP kernel replays observed sleep history from the well-rested
  prior (4-day lookback) and advances through the same wake gaps and planned
  windows as the hard checks. Raises `ValueError` on the same ordering
  violations as `check_sleep_feasibility`.
- `app/planning/reactive_review.py::review` — attaches
  `result['soft_feasibility']` (kernel label `ump-vl2021-bprime`, per-proposal
  rows, assumptions) computed with the real oscillator-derived `delta_phi`;
  absent when the model is unavailable, exactly like before.

The hard-threshold report (`sleep_onset_pressure_low`,
`sleep_maintenance_pressure_low`, thresholds, checks) is unchanged: Model A
(DBB84/BA99 pipeline) and Model B (PR07) remain fully callable for research
comparison; the UMP kernel is the Route 1 default Layer 1 kernel exposed
through `app/sleep_model/literature.py`.

## 8. Verification

```bash
ROOSTER_IMPORT_PATH=app.invocation ROOSTER_RESET_FN=app.invocation.reset_isolated_db \
  D:/Environments/Miniforge/envs/205agent/python.exe -m pytest tests -q
# 590 passed, 14 skipped (50 new: kernel anchors + soft integration)

D:/Environments/Miniforge/envs/205agent/python.exe -m benchmarks.ump_vl2021_comparison
D:/Environments/Miniforge/envs/205agent/python.exe -m benchmarks.physiology_comparison
```
