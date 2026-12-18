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
- **Exogenous melatonin: chronobiotic-only boundary, with one documented sign
  correction.** The pinned upstream Breslow13 transcription (and the paper's
  printed Equations 4-5) couple the melatonin drive with minus signs
  (`−ηM`, `−ζM`). We verified numerically that those signs simulate a
  melatonin PRC antiphase to the paper's own Figures 4-5 — advance/delay
  sides swapped around the *same* ≈ DLMO+1 h crossover (a pure sign-flip
  signature for a sinusoid-type PRC) — and that they make an evening dose act
  in the same direction as evening light, contradicting the paper's narrative
  ("exogenous melatonin has the opposite effect" to light). The oral (H3)
  path therefore implements `+ηM/+ξM` as a documented deviation: the
  simulated PRC reproduces the published direction (evening / pre-DLMO doses
  advance; biological-night / morning doses delay; 3 mg shifts more than
  0.5 mg). The endogenous path keeps the pinned signs verbatim (without doses
  plasma `H2 ≪ H_sat`, so the coupling sign is numerically irrelevant there),
  which preserves the zero-dose build bit-for-bit. The magnitude of the
  modeled shifts (≈ 0.05-0.15 h per 3 mg dose under constant dark) is smaller
  than the paper's ~1 h protocol PRCs — a known limitation recorded in the
  module deviations, not hidden by parameter tuning.
- **Population pharmacokinetics, not personalized dosing.** The dose channel
  uses fixed population defaults (ε = 0.10 first-pass survival, 5.0 L blood
  volume, instant bolus instead of a finite absorption profile), reported
  verbatim in every result's provenance together with the dose-handling
  summary (applied/merged/ignored counts). Doses outside the evaluation
  window are filtered and counted; same-instant doses merge into one bolus;
  input bounds are `0 < dose_mg ≤ 10`. Zero-dose runs stay byte-identical to
  the pre-dose endogenous-only build (`H3 ≡ 0`), so no existing consumer,
  checkpoint or frozen fixture is disturbed.
