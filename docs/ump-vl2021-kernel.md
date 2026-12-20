# Route 1 Layer 1 kernel: UMP + Vital-Lopez (2021)

Status: implemented (Route 1, decided spec). This document records the exact
equations, the two deliberate deviations from the printed supplementary
material, the circadian phase anchoring, and the soft-feasibility contract.

All outputs are model calculations, not clinical fatigue or fitness judgments.
Oral melatonin doses (``melatonin_doses``) contribute only the Breslow13
chronobiotic phase shift through the exogenous ``H3`` channel -- an
**experimental** empirical delta-M swap-out coupling (see ADR-0003) driven by
an oscillator aligned to the profile's habitual steady state (warm-up
converged like the Forger99 habit prior; modeled CBTmin ≈ 03:46 and DLMO ≈
20:46 home-local for 23:00-07:00 habits); no acute hypnotic effect is
modeled, and rows before the first effective dose read exactly the zero-dose
baseline.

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
wake, sleep debt 0.41 @ 32 h, 0.46 @ 48 h. The plan-B' 16w/8s fixed point's
**07:00 wake state** is the published well-rested level (Ramakrishnan 2016a
p. 3): `d(07:00) = d0 = L0/U`, `S(07:00) ≈ 176.19 ms` (`S0 = 176 ms`), and
the 24 h cycle mean of `d` is `D_MEAN_HABITUAL_BPRIME ≈ 0.314576`.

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

## 4. Deviation 2 — Plan B' 07:00-wake fixed-point asymptote (decided)

Eq (S5) drives the sleep debt toward `-2` during sleep. At any daily-cycle
fixed point the net debt change vanishes, so the exact 24 h cycle mean of `d`
is `(W*1 + S*D)/24` for wake `W` and sleep `S` hours. The paper value
`D = -2` pins the 16w/8s cycle mean on exactly `0`, far below the calibrated
well-rested level `d0 = 0.2817`: long-horizon simulation drifts away from the
initial state and `S`, `L`, `P` collapse (paper-mode benchmark: sleep-end
`S ≈ 31.1 ms` after 30 days, `d ≈ -0.043`).

The first B' revision (`3*d0 - 2 ≈ -1.15493`, pre-Issue-#13) pinned the
16w/8s **cycle mean** on `d0`; the Issue #13 calibration instead pins the **07:00 wake state** on `d0`.
Ramakrishnan et al. (2016b), Table 3, reports `S0 = 176 ms` and
`L0 = 140 ms`; Ramakrishnan et al. (2016a), p. 3, describes initialization
at the end of an 8 h baseline. The exact recurring fixed point is a calibration
choice rather than a stated paper result.
Anchoring the mean pulled the 07:00 wake state down to `d(07:00) ≈ 0.2472`,
`S(07:00) ≈ 160.8 ms` (15 ms below `S0`), and a well-rested 23:00 onset
terminated spontaneously at only 6.11 h instead of the paper-calibrated
8.00 h. (Attribution: 6.11 h is the joint effect of the pre-#13 clock origin
2.0 *and* the old asymptote; fixing the origin alone -- 5.0 with the old
asymptote -- already restores the 23:00 spontaneous duration to ≈ 6.87 h,
and the paper-calibrated 8.00 h requires both fixes together.)

**Plan B' (Issue #13, Hans decided)**: replace the sleep-branch asymptote
with the exact closed form that pins the 16w/8s fixed point's 07:00 wake
state identically on `d0`. Solving the 16 h wake branch from `d0` and
requiring the 8 h sleep segment to return to `d0`:

```
d_bed  = 1 - (1 - d0) * exp(-16/tau_la)              = 0.346944
d_sleep = (d0 - d_bed * exp(-8/tau_la)) / (1 - exp(-8/tau_la))
        ≈ -1.0562721589185895
```

The exact 16w/8s 24 h cycle mean is exposed as
`D_MEAN_HABITUAL_BPRIME = (16 + 8*d_sleep)/24 ≈ 0.3145759470271368` (the
wake state sits on `d0` at 07:00 and rises during the day, so the mean is
above `d0`). At the fixed point: `d(07:00) = d0` to machine precision,
`S(07:00) ≈ 176.188 ms` (`S0 = 176 ms`), `L(07:00) = U*d0 = 140 ms = L0`,
and 30 days of 8 h/night cycles from the converged fixed point return the
state bitwise (zero drift, days 10-30). Runs from the well-rested prior
converge onto the same fixed point (per-cycle contraction
`e^(-24/tau_la) ≈ 0.867`).

The paper-verbatim asymptote (`-2`, no floor) remains available as
`mode='paper'` for benchmark comparison (`benchmarks/ump_vl2021_comparison.py`).

### Protective sleep-debt floor

`SLEEP_DEBT_FLOOR = ((24 - 8.9) + 8.9 * d_sleep) / 24 ≈ 0.237466` is the
linearized 24 h cycle-mean debt of a hypothetical 8.9 h/night sleeper under
plan B' (the same linear estimate as `D_MEAN_HABITUAL_BPRIME`; the exact
fixed-point cycle mean at 15.1 h wake / 8.9 h sleep is ≈ 0.26958 -- the two
coincide only when wake = 2·sleep, as at 16w/8s). The
floor clamps `d` (hence `L = U*d`) during sleep with an exact seam split
(analytic advance to the crossing time, then constant `L`), so extended
multi-day hypersomnia cannot drive `L/S/P` below a physically reasonable
level (`min S = 128.0 ms` after 30 days of 12 h/night). It never engages in
the 8 h/night steady state (debt oscillates in
[d0, d_bed] = [0.28169, 0.34694], above the floor) and does not affect normal
recovery responses.

## 5. Circadian phase anchoring and delta_phi injection

The kernel evaluates every circadian quantity at

```
t_circ = local_hours_since_midnight - CIRCADIAN_ORIGIN_HOURS + delta_phi(t)
```

with `CIRCADIAN_ORIGIN_HOURS = 5.0` (Issue #13 primary-source calibration;
previously 2.0, which placed every anchor 3 h early). With `delta_phi = 0`
the kernel is the verbatim Vital-Lopez (2021) model under the primary-source
anchor, chosen so `C(t_circ)` is equivalent to
`sum_i a_i * sin(i * 2*pi * (h - 2.5) / 24)` in local hours `h` and the
published 24 h behavior reproduces the papers' hard anchors:

- Eq (S2) maximum (worst alertness, shortest SOL) at ~06:30 local;
- Eq (S2) minimum (wake-maintenance zone, longest SOL) at ~22:30 local;
- Eq (3) termination-threshold evening zenith at ~20:30 local.

These match Ramakrishnan 2016b Fig 5B/6B/7B, Vital-Lopez 2021a Fig 2A and
Fig 5-6, and Vital-Lopez 2021b p. 3 (`340 ms` @ 19 h wake / 02:00, `460 ms`
@ 24 h wake / 07:00) and p. 7 (`274 ms` waking peak) -- see the measured
9-anchor table in ADR-0003 and
`tests/test_ump_vl2021_kernel.py::test_anchor_*`.

**Biological CBTmin vs UMP alertness peak.** The UMP `C(t)` worst-alertness
peak (06:30 local) is a different quantity from the biological
core-body-temperature minimum: the entrained Forger99 CBTmin for 23:00-07:00
habits sits at ~03:46 local (`app/sleep_model/entrainment.py`; the verbatim-
paper nominal anchor is `NOMINAL_CBTMIN_LOCAL_HOUR = 3.5`), and `P = S +
kappa*C` worst alertness lags CBTmin by ~2-3 h. The two anchors must never be
conflated: `NOMINAL_CBTMIN_LOCAL_HOUR` maps a measured oscillator state to
delta_phi (biological phase), while `CIRCADIAN_ORIGIN_HOURS = 5.0` positions
the UMP waveform (behavioral alertness).

`delta_phi(t)` (hours) is injected from the existing Forger99 / endogenous
Breslow13 engines via `circadian_phase_offset_hours(x, xc, at_utc, ...)`: the
body clock lead/lag of the oscillator's instantaneous state, where `(x, xc)`
and `at_utc` are always the same sampled instant. The sign convention is the
classic jet-lag statement: **negative when the internal clock lags local time
(e.g. after eastward travel), positive when it runs ahead (e.g. after westward
travel)**.

### Entrained baseline (product anchoring)

The nominal reference point is the profile's own **entrained baseline**: the
CBTmin local hour and minute-grid limit cycle that the same Forger99
oscillator used by the habit initialization (`prior`) settles on under the
profile's habitual sleep hours and the home light prior
(`app/sleep_model/entrainment.py`, cached per (bed, wake, light, integrator)
configuration). The oscillator state is read against that orbit by
nearest-point inversion -- not by assuming a uniform angular rate for the raw
`atan2` phase, which varies with light and would leave an O(0.5 h) systematic
wobble even on the entrained cycle. Therefore:

- any habitual schedule (22:00-06:00, 23:00-07:00, 01:00-09:00, ...) without
  travel and without a light/phase shift yields `delta_phi(t) == 0` on the
  baseline orbit (float-exact on the orbit; product trajectories ride the
  orbit to integrator precision, ~1e-5 h), and the product path degenerates
  **100%** to the verbatim Vital-Lopez (2021) model (spec 1);
- a real cross-timezone relocation or light shift tilts `delta_phi` away from
  zero with the classic jet-lag sign (eastward < 0, westward > 0), because the
  oscillator re-entrains toward the destination light-dark cycle while the
  anchor stays the habitual equilibrium (spec 6's cross-timezone translation).

Each planned sleep block is evaluated in its own local frame: the block's
`timezone` when present, else the profile `home_timezone`. The baseline hour
is frame-universal (an adapted CBTmin sits at the same local hour), so the
per-proposal `delta_phi` in the destination frame is the classic lead/lag.
Without `baseline=`, `circadian_phase_offset_hours` keeps the verbatim-paper
anchor (`NOMINAL_CBTMIN_LOCAL_HOUR = 3.5`) for research use.

Cross-timezone / photopic shifts therefore translate the UMP's `C(t_circ)` and
the Eq (3) threshold `T` in lock-step; with `delta_phi = 0` the model is
bit-identical to the paper configuration.

## 6. Behavioral anchors (calibration persona)

The Vital-Lopez (2021) validation population is young adults with habitual
sleep <= 8 h/night carrying sleep debt >= habitual. The documented persona is
the **7 h/night habitual sleeper (23:00-06:00) at its plan-B' cycle fixed
point**. Measured values under the Issue #13 calibration
(`benchmarks/ump_vl2021_comparison.py`):

| Quantity | Value |
|----------|-------|
| 23:00 spontaneous duration | 10.89 h (recovery extension past the 7 h habitual window; the 8 h-baseline population anchor is 7.99 h, see ADR-0003) |
| 15:00 spontaneous duration | 3.13 h (short nap) |
| 17:00 spontaneous duration | 3.34 h (short side of the bifurcation) |
| Bifurcation onset (short->long, 6 h boundary) | 18.25 local (the V12 sleep-deprived state's published boundary stays 15:00-17:00) |
| SOL 04:00 / 05:00 (awake persona) | 1.40 / 1.05 min (daily minimum) |
| SOL 20:00 / 21:00 (WMZ plateau) | 8.96 / 8.96 min |
| SOL 23:00 | 8.16 min |
| Alertness P peak (awake persona) | ~06:30 local (the calibrated C(t) peak) |
| SOL shift error at delta_phi = +6 h | 0.0 min |

The paper's own hard anchors for the 8 h-baseline population (16w/8s fixed
point) are pinned separately in `tests/test_ump_vl2021_kernel.py::test_anchor_*`:
SOL ≈ 11.7 min, spontaneous duration ≈ 7.99 h, SE ≈ 97.6% for the recurring
23:00-07:00 night.

## 7. Default-kernel wiring and soft-feasibility contract

### 7.1 Layer 1 kernel selection

`app/sleep_model/literature.py` carries the kernel registry
(`LAYER1_KERNELS` + `resolve_layer1_kernel`): the default main kernel is
`ump_vl2021`; `dbb84`, `ba99` and `pr07` are explicit research-comparison
selections. `pipeline.run(..., kernel=...)` / `api.compute(..., kernel=...)`
attach per-row fields of the selected kernel on top of the untouched legacy
compat fields (`provenance['legacy_compat_fields']`):

- `ump_vl2021` (default): every trajectory row reports the Vital-Lopez (2021)
  outputs -- `ump_S_ms`, `ump_debt`, `ump_alertness_ms` (Eq 1), `ump_sol_min`
  (Eq 2), `ump_phase_offset_hours` -- with the UMP state `(S ms, d)` replayed
  along the trajectory's own sleep/wake segments from the observed-sleep
  replay (the same well-rested-prior convention the soft layer uses), and
  `delta_phi` measured from each row's own oscillator state against the
  profile's entrained baseline orbit. Units are registered in
  `app/sleep_model/api.py::UNITS` one-to-one with the emitted numerics.
- `dbb84` / `ba99`: per-row `onset_feasible` / `onset_margin` /
  `maintenance_margin` / `upper_threshold` / `lower_threshold` from the named
  five-harmonic threshold variant (no UMP fields).
- `pr07`: per-row PR07 paper-variant integration on the shared trajectory
  (`V_v_mV`, `V_m_mV`, `H_nM`, `onset_feasible`, `sleep_branch_exists`,
  `onset_margin_mV`; documented initial state (-8 mV, 1 mV, 12 nM)).

The selection is recorded as `result['physiology_kernel']` and
`provenance['physiology_kernel']`. `result['full_trace']` is the unclipped
trajectory from the knowledge cutoff (forecast) or window start
(retrospective), so phase consumers can match oscillator states at instants
before a clipped evaluation window.

### 7.2 Soft metrics (one shared row builder)

`soft_metrics_row` in `app/sleep_model/sleep_forecast.py` is the single
builder behind both soft surfaces; field semantics:

- `sleep_latency_minutes` (Eq 2), `latency_band` ('facilitated' <= 5 min,
  'neutral' <= 15, 'resisted' > 15), `soft_score = 1/(1 + SOL/10)`,
  `alertness_ms` (Eq 1);
- `spontaneous_sleep_duration_hours` (Eq 3), `planned_hours`;
- `unfilled_plan_hours` -- planned window longer than the natural sleep (plan
  time natural sleep cannot fill);
- `truncation_deficit_hours` -- natural sleep lost because duty/wake truncates
  it (the sleep-science truncation deficit; the pre-rework
  `lost_natural_sleep_hours` value, renamed so the two gaps cannot be
  confused);
- `critical_onset_clock_hours` / `cliff_margin_hours` / `cliff_side` --
  bifurcation distance and side (`None` when no long-sleep onset exists in the
  search window);
- `onset_clock_hours` / `phase_offset_hours` / `kernel` label
  (`ump-vl2021-bprime` / `ump-vl2021-paper` via `kernel_label`).

- `app/sleep_model/sleep_forecast.py::sleep_expectation` -- one planned block
  (subset above, no `alertness_ms`).
- `app/planning/sleep_feasibility.py::assess_soft_feasibility` -- ordered
  proposals; the UMP kernel replays observed sleep history from the well-rested
  prior (4-day lookback, or a caller-supplied `initial_state` at the anchor)
  and advances through the same wake gaps and planned windows as the hard
  checks. Each proposal is evaluated in its own local frame (its `timezone`,
  else `home_timezone`); `phase_offset_hours` is the anchor-level delta_phi,
  `proposal_phase_offsets` overrides per proposal (mapping over exactly the
  proposal ids, or a sequence aligned with them). Raises `ValueError` on the
  same ordering violations as `check_sleep_feasibility`.

### 7.3 Soft advisories and review consumption

`assess_soft_feasibility` grades the continuous metrics into structured
advisories (`soft_issues`) and a composite status (`soft_status`: 'ok' or
'risk'), with documented flagging thresholds
(`SOFT_LATENCY_RESISTED_MINUTES = 15`, `SOFT_TRUNCATION_HOURS = 1.0`,
`SOFT_CLIFF_MARGIN_HOURS = 1.0`):

- `soft_onset_latency` -- predicted SOL in the resisted band
  (wake-maintenance-zone onset risk);
- `soft_truncation_deficit` -- natural-sleep truncation beyond 1 h;
- `soft_cliff_margin` -- planned onset on the short-nap side within 1 h of the
  short-nap/long-sleep bifurcation boundary (state-dependent; ~18:25 local for
  the rested 7 h persona, 15:00-17:00 for the published V12 sleep-deprived
  anchor state).

`app/planning/reactive_review.py::review` computes the soft layer in its own
guarded block (a soft-layer `ValueError` reports
`result['soft_feasibility_unavailable']` and never truncates the legacy hard
report or flips `feasible`) and really consumes it: the result carries
`result['soft_feasibility']` (per-proposal rows with oscillator-matched
`delta_phi` -- each proposal's offset comes from the trajectory row closest to
its own start, in its own frame; the anchor-level offset from the row closest
to the anchor) plus the top-level `result['soft_advisories']` risk hints that
ride into the agent's issue-review summary. The legacy verdict, issues,
thresholds and metrics are untouched; when the model itself is unavailable the
soft block is absent, exactly like before.

The hard-threshold report (`sleep_onset_pressure_low`,
`sleep_maintenance_pressure_low`, thresholds, checks) is unchanged: Model A
(DBB84/BA99 pipeline) and Model B (PR07) remain fully callable as comparison
selections (`kernel='dbb84'/'ba99'/'pr07'`, `compare_models`,
`dbb84_feasibility`, `pr07_feasibility`); the UMP kernel is the Route 1
default Layer 1 main kernel exposed through `app/sleep_model/literature.py`.

## 8. Verification

```bash
ROOSTER_IMPORT_PATH=app.invocation ROOSTER_RESET_FN=app.invocation.reset_isolated_db \
  D:/Environments/Miniforge/envs/205agent/python.exe -m pytest tests -q
# all passed, 14 skipped (Issue #13 calibration: 9 primary-source hard anchors
# pinned in tests/test_ump_vl2021_kernel.py; frozen provenance fixtures
# re-recorded for the calibrated kernel)

D:/Environments/Miniforge/envs/205agent/python.exe -m benchmarks.ump_vl2021_comparison
D:/Environments/Miniforge/envs/205agent/python.exe -m benchmarks.physiology_comparison
```
