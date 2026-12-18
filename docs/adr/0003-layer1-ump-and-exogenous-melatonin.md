# Layer 1 final shape: Forger99 + Breslow13 (chronobiotic only) feeding UMP + Vital-Lopez (2021)

Layer 1 physiology is now pinned to one composition and one set of boundaries:

**Forger99 + Breslow13 (with exogenous `H3` chronobiotic phase shift, no acute
hypnotic modeling) → UMP + Vital-Lopez (2021) with the plan-B' analytic
asymptote `d_sleep = 3·d0 − 2`.** The Breslow13 oral-dose channel models only
the published chronobiotic phase-shift effect: an oral dose enters the sixth
state `H3` as an instantaneous bolus (`ε = 0.10`, `V_blood = 5.0 L`,
`Mw = 232.278 g/mol` → ≈ 86 103.72 pM per mg of dose), feeds plasma `H2` via
`βAP` (analytic plasma peak `t_peak = ln(βCP/βAP)/(βCP − βAP) ≈ 1.17 h`,
matching the paper's ~1.2 h narrative), and the resulting receptor drive
`M(H2)` perturbs the limit-cycle oscillator. The dose-induced phase shift is
measured against the same oscillator without doses under the same light, and
is added to the UMP kernel's `delta_phi`, translating `C(t)` and the Eq (3)
threshold `T(t)` — and therefore SOL, natural sleep duration, truncation gap
and bifurcation margins — exactly like any other phase offset. No acute
hypnotic term (no sleep-onset threshold lowering, no arousal-threshold
change) exists anywhere in the model, and no surface recommends, optimizes,
or auto-generates doses.

## Consequences

- **Why the plan-B' analytic asymptote instead of refitting from secondhand
  figure extractions.** Eq (S5)'s printed sleep asymptote (`−2`) drifts the
  multi-month debt state away from the calibrated population; refitting the
  asymptote by digitizing published curves would import secondhand readout
  error into a first-class parameter for no traceable gain. The analytic
  fixed point `d_sleep = 3·d0 − 2` is derived from the published equation set
  itself (the 16w/8s cycle mean lands exactly on the well-rested level
  `d0 = L0/U`), keeps every published equation intact, and is verifiable in
  closed form.
- **Why PR07 stays as a backup comparison kernel.** PR07 (Phillips &
  Robinson 2007) is the only fully published wake-sleep regulatory alternative
  whose equations we hold verbatim; it remains callable (`kernel='pr07'`,
  `compare_models`, `pr07_feasibility`) as a research comparison, but it is
  autonomous (it cannot replay prescribed sleep without extra forcing) and
  does not produce the continuous sleep-latency / sleep-duration outputs the
  product needs, so it is not a main-kernel candidate.
- **Why TPMA was rejected.** The TPMA alertness candidate evaluated during
  Route 1 selection was dropped because its equation set could not be pinned
  to a single citable primary source at the precision our executable contract
  requires (per-value provenance for every constant), and it lacks the
  published sleep-latency and spontaneous-duration equations that Layer 1
  must expose. The kernel registry keeps only selections whose equations and
  parameters are traceable to a pinned source.
- **Exogenous melatonin: chronobiotic-only boundary, with an experimental
  empirical coupling ("plan A" rework, PR #8).** The pinned upstream
  Breslow13 transcription's printed receptor coupling (`−ηM`, `−ζM`) and the
  previously attempted `+ηM/+ξM` flip were both rejected by a deep audit
  against the primary sources: the printed signs simulate a melatonin PRC
  antiphase to the paper's own Figures 4-5, and the flipped signs give the
  right direction but the wrong magnitude and crossover (the crossover lands
  ~5.4 h late on the real entrained clock, peak amplitude ~0.05 h instead of
  ~1 h). The oral (`H3`) path therefore implements the **delta-M swap-out
  empirical form, explicitly labeled `experimental`**: after the first
  effective dose the oscillator couples only to the dose-induced excess
  receptor drive `ΔM = M(H2) − M0` (`M0` = the synchronized no-dose baseline
  drive under the same light), applied outside the `κ` division with the
  pinned coefficients swapped (`g_x = 0.54/h` on `dx/dt`, `g_xc = 0.04/h` on
  `dxc/dt`; `Mmax = 0.019513` dimensionless), while the pinned `−ηM0/κ` /
  `−ζM0/κ` terms keep the printed minus signs verbatim. Before the first
  effective dose the run follows the pinned five-state path bit-for-bit, so
  zero-dose outputs, golden fixtures and checkpoint identities are untouched.
  The form has **no** author MATLAB code, formal erratum, or independent
  certification: it reproduces the published PRC direction and approximate
  amplitude, not an exact reproduction of the original figures. Under the
  Burgess 2008/2010-style ultra-short protocol check (3 daily doses, 1.5 h
  dark + 2.5 h at 200 lux, DLMO = CBTmin − 7 h axis) the modeled 3×3.0 mg
  advance/delay peaks land at ≈ +0.92 h / −0.91 h with the advance→delay zero
  crossing at ≈ DLMO + 1.1 h, but the advance-peak timing is still ~1.6-2.2 h
  early; individual CYP1A2 (40-130x) and bioavailability (2.5%-15%) variation
  and MT1/MT2 receptor desensitization are not modeled; only the chronobiotic
  phase shift is modeled (no acute hypnotic effect).
- **Exogenous-channel oscillator alignment: habitual steady-state warm-up,
  not a pinned start state.** Binding the fixed numerical initial state
  `(-0.219, -1.22, 0.519, 0, 0)` to the prediction start made the same dose
  hit different circadian phases depending on when the forecast was launched
  (the modeled 18:00 dose's next-night shift swung from −0.09 h to +0.07 h as
  the start moved 08:00→12:00→16:00). The exogenous channel now aligns the
  Breslow13 oscillator to the user's habitual steady state: a cached
  (`lru_cache`) warm-up converges the oscillator on the synthetic habitual
  day (sleep-gated dark during the habit sleep hours, flat 250 lux × light
  factor while awake), and the initial state is read at the prediction
  start's home-local clock hour (refined to the exact instant). For
  23:00-07:00 habits this reproduces the population anchors (modeled CBTmin ≈
  03:46, DLMO ≈ 20:46 home-local, with DLMO := CBTmin − 7 h). The same dose
  now yields the same next-night offset from any prediction start, and the
  real-clock direction matches the published PRC (18:00 → advance; 23:30 and
  05:00 → delay). The pinned numerical default remains the zero-dose and
  integrated-component default; explicit `initial_state`/`checkpoint`
  callers keep their override capability.
- **Population pharmacokinetics, not personalized dosing.** The dose channel
  uses fixed population defaults (ε = 0.10 first-pass survival, 5.0 L blood
  volume, instant bolus instead of a finite absorption profile), reported
  verbatim in every result's provenance together with the dose-handling
  summary (applied/merged/ignored counts). Doses outside the evaluation
  window are filtered and counted; same-instant doses merge into one bolus;
  input bounds are `0 < dose_mg ≤ 10`. Zero-dose runs stay byte-identical to
  the pre-dose endogenous-only build (`H3 ≡ 0`), so no existing consumer,
  checkpoint or frozen fixture is disturbed.
