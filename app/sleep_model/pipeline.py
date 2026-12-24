"""Pure physiological pipeline used by the public model API."""
from copy import deepcopy
from datetime import timedelta
from .normalize import normalize, dt, stamp, interval, merge
from .initialization import build_state
from .simulation import simulate
from .sleep_forecast import forecast_sleep
from .literature import (advance_sleep_inertia, advance_ump, alertness_impairment,
                         baseline_orbit_hours, compare_models, dbb84_feasibility,
                         entrained_baseline, local_clock_hours, phase_coordinates,
                         resolve_layer1_kernel, sample_row_phase_offset,
                         sleep_inertia_rt_eff, sleep_latency_minutes,
                         state_from_sleep_history)
from .ump import wrap_pm12

#: Legacy trace-row fields preserved verbatim on every kernel selection. The
#: default ``ump_vl2021`` kernel adds the UMP fields on top of these; the
#: ``dbb84``/``ba99``/``pr07`` comparison selections replace only the added
#: kernel fields, never the legacy ones.
LEGACY_COMPAT_FIELDS = ('S', 'x', 'xc', 'n', 'C', 'inertia', 'phase_rad', 'amplitude',
                        'asleep', 'sleep_source', 'light_lux', 'light_source')

#: Per-row fields added by each non-default comparison kernel selection.
KERNEL_ROW_FIELDS = {
    'ump_vl2021': ('ump_S_ms', 'ump_debt', 'ump_alertness_ms', 'ump_sol_min',
                   'ump_phase_offset_hours'),
    'dbb84': ('onset_feasible', 'onset_margin', 'maintenance_margin',
              'upper_threshold', 'lower_threshold'),
    'ba99': ('onset_feasible', 'onset_margin', 'maintenance_margin',
             'upper_threshold', 'lower_threshold'),
    'pr07': ('V_v_mV', 'V_m_mV', 'H_nM', 'onset_feasible', 'sleep_branch_exists',
             'onset_margin_mV'),
}

#: Documented PR07 comparison initial state (V_v, V_m, H), the same the
#: literature benchmark tests use for ``compare_models``.
PR07_COMPARE_INITIAL = (-8.0, 1.0, 12.0)


def _annotate_ump(trace, observed_sleep, profile, config, melatonin_shifts=None):
    """Replay the default UMP kernel along the trace and attach row fields.

    The UMP state ``(S ms, d)`` starts from the observed-sleep replay at the
    first trace instant (the same well-rested-prior convention the planning
    soft layer uses), then follows the trajectory's own sleep/wake segments
    exactly (the analytic ``advance_ump`` is composable, so row-to-row steps
    equal one whole-segment step to floating precision). Every row reports the
    Vital-Lopez (2021) outputs at its own local clock, with ``delta_phi``
    measured from the row's own oscillator state against the profile's
    entrained baseline orbit -- ``(x, xc)`` and the clock instant are always
    the same row, so no state is ever evaluated against another instant's
    clock.

    ``melatonin_shifts`` (optional, aligned with ``trace``) carries the
    exogenous-melatonin chronobiotic phase shift per row: the combined
    ``delta_phi`` is the wrapped sum of the Forger99 offset and the shift, and
    every circadian evaluation (alertness, SOL) consumes the combined phase.
    On top of the UMP fields, the opt-in ``enable_sleep_inertia`` flag
    (default off, McCauley et al. 2024) replays the dynamic sleep-inertia state
    ``h(t)`` along the same rows: awake decay ``dh/dt = -nu*h`` and sleep
    evolution Eq (7)+(9) ``dh/dt = -nu*(h - gamma*max(0, p_tilde - p_f))``
    with the left-edge row's base UMP alertness ``p_tilde`` (ms, without
    inertia), plus per-row ``ump_sleep_inertia_h`` (ms, PVT millisecond scale)
    / ``ump_RT_eff_ms = P + xi_h*h`` (ms). ``h(t)`` is seeded at ``0.0`` at the
    first trace row (observed sleep history before the window is not replayed
    into ``h``; documented limitation). Flag-off rows carry no extra fields and
    are byte-identical to the pre-overlay model.

    Rows additionally carry the separate ``melatonin_phase_shift_hours`` so
    consumers can decompose the two contributions.
    """
    if melatonin_shifts is not None and len(melatonin_shifts) != len(trace):
        raise ValueError('melatonin phase shifts must align with the trajectory rows')
    if not trace:
        return
    home_timezone = profile.get('home_timezone', 'UTC')
    baseline = entrained_baseline(profile, config)
    state = state_from_sleep_history([interval(record) for record in observed_sleep],
                                     anchor_utc=dt(trace[0]['time_utc']))
    # Batch pre-indexed orbit lookup: resolve every phase-available row's
    # nearest baseline-orbit hour in one vectorized pass (cKDTree over the
    # cached orbit) instead of a 1440-point scan per row. Rows excluded here
    # (missing/non-finite coordinates or amplitude < 1e-3, judged by the same
    # shared ``phase_coordinates`` predicate the scalar path applies) fall
    # back to the scalar path inside ``sample_row_phase_offset`` and return
    # ``default`` exactly as before.
    orbit_hours = [None] * len(trace)
    batch_rows, batch_x, batch_xc = [], [], []
    for index, row in enumerate(trace):
        coords = phase_coordinates(row.get('x'), row.get('xc'))
        if coords is None:
            continue
        batch_rows.append(index)
        batch_x.append(coords[0])
        batch_xc.append(coords[1])
    if batch_rows:
        hours = baseline_orbit_hours(batch_x, batch_xc, baseline.orbit)
        for index, hour in zip(batch_rows, hours):
            orbit_hours[index] = float(hour)
    previous = None
    enable_sleep_inertia = bool(config.get('enable_sleep_inertia', False))
    sleep_inertia_h = 0.0
    previous_alertness = None
    for index, row in enumerate(trace):
        instant = dt(row['time_utc'])
        if previous is not None:
            elapsed_hours = (instant - dt(previous['time_utc'])).total_seconds() / 3600.0
            state = advance_ump(state, elapsed_hours, asleep=bool(previous['asleep']))
            if enable_sleep_inertia:
                sleep_inertia_h = advance_sleep_inertia(
                    sleep_inertia_h, elapsed_hours, asleep=bool(previous['asleep']),
                    alertness_ms=previous_alertness if previous['asleep'] else None)
        offset = sample_row_phase_offset(
            row, instant, home_timezone=home_timezone, baseline=baseline, default=None,
            orbit_hour=orbit_hours[index])
        clock = local_clock_hours(instant, home_timezone=home_timezone)
        melatonin_shift = melatonin_shifts[index] if melatonin_shifts is not None else None
        if melatonin_shift is None:
            phase = offset if offset is not None else 0.0
            row['ump_phase_offset_hours'] = offset
        else:
            # Exogenous-melatonin mode: combined delta_phi = Forger99 offset +
            # melatonin chronobiotic shift (wrapped); phase-unavailable Forger99
            # rows contribute 0 exactly like the no-dose path.
            phase = wrap_pm12((offset if offset is not None else 0.0) + melatonin_shift)
            row['ump_phase_offset_hours'] = (None if offset is None else phase)
            row['melatonin_phase_shift_hours'] = melatonin_shift
        row['ump_S_ms'] = state[0]
        row['ump_debt'] = state[1]
        alertness = alertness_impairment(state[0], state[1], clock,
                                         phase_offset_hours=phase)
        row['ump_alertness_ms'] = alertness
        row['ump_sol_min'] = sleep_latency_minutes(state, clock_hours=clock,
                                                   phase_offset_hours=phase)
        if enable_sleep_inertia:
            row['ump_sleep_inertia_h'] = sleep_inertia_h
            row['ump_RT_eff_ms'] = sleep_inertia_rt_eff(alertness, sleep_inertia_h)
        previous_alertness = alertness
        previous = row


def _annotate_thresholds(trace, variant):
    """Attach the named DBB84/BA99 five-harmonic threshold gates per row."""
    for row in trace:
        if row.get('C') is None:
            for key in KERNEL_ROW_FIELDS['dbb84']:
                row[key] = None
            continue
        row.update(dbb84_feasibility(row['S'], row['C'], phase_rad=row['phase_rad'],
                                     variant=variant))


def _annotate_pr07(trace):
    """Attach the PR07 (paper drive variant) comparison state per row."""
    comparison = compare_models(trace, pr_initial=PR07_COMPARE_INITIAL)
    for row, pr in zip(trace, comparison['pr07']):
        row.update(pr)


def _exogenous_melatonin_channel(full_trace, snapshot, melatonin_doses, melatonin_config,
                                 config=None):
    """Exogenous-melatonin chronobiotic phase channel over the trajectory grid.

    Runs the Breslow13 component twice on the trajectory's own instants (the
    per-interval light comes from each interval's left-edge trajectory row,
    the same convention the melatonin component block uses), once with the
    supplied doses and once without, and returns the per-row chronobiotic
    phase shift. The rows are annotated in place with
    ``melatonin_phase_shift_hours``. Doses apply within this window only;
    out-of-window doses are filtered and counted in the surfaced provenance.

    The oscillator starts from the habitual steady-state warm-up alignment
    (:func:`app.sleep_model.entrainment.melatonin_aligned_initial_state`) at
    the trajectory start's home-local clock -- built from the normalized
    profile's home timezone, habit bed/wake hours and the home light prior at
    the pipeline's own light factor -- so the dose hits the user's real
    circadian phase regardless of the prediction start. The alignment source
    is surfaced in the channel summary's ``initialization``.
    """
    from .entrainment import (MELATONIN_ALIGNMENT_LABEL, melatonin_aligned_initial_state,
                              melatonin_phase_offsets)
    instants = [dt(row['time_utc']) for row in full_trace]
    for previous, current in zip(instants, instants[1:]):
        if current <= previous:
            raise ValueError('legacy trajectory grid is not strictly increasing')
    luxes = []
    labels = []
    chosen = None
    position = 0
    for left in instants[:-1]:
        while position < len(full_trace) and instants[position] <= left:
            chosen = full_trace[position]
            position += 1
        if chosen is None:
            chosen = full_trace[0]
        luxes.append(float(chosen['light_lux']))
        labels.append(chosen['light_source'])
    profile = snapshot.get('profile') or {}
    aligned = melatonin_aligned_initial_state(profile, instants[0], config=config,
                                              melatonin_config=melatonin_config)
    shifts, meta = melatonin_phase_offsets(
        melatonin_doses, grid_utc=[stamp(instant) for instant in instants],
        light_lux=luxes, light_provenance=labels, config=melatonin_config,
        initial_state=aligned)
    for row, shift in zip(full_trace, shifts):
        row['melatonin_phase_shift_hours'] = shift
    summary = dict(meta['summary'])
    # The pipeline built the aligned state itself: record the alignment source
    # explicitly instead of the component's generic caller-supplied label.
    summary['initialization'] = MELATONIN_ALIGNMENT_LABEL
    summary['window_start_utc'] = stamp(instants[0])
    summary['window_end_utc'] = stamp(instants[-1])
    return {'summary': summary, 'phase_shift_hours': list(shifts)}


def run(snapshot, blocks, *, start_utc=None, end_utc=None, mode='forecast', config=None,
        kernel=None, melatonin_doses=None, melatonin_config=None):
    """Run the deterministic physiological pipeline over an evaluation window.

    ``snapshot`` and ``blocks`` must be private copies owned by the caller;
    ``config`` must be a fully resolved configuration dict. Returns every
    physiological intermediate and output needed by the legacy orchestration
    and the public API; policy composition stays with the callers. Raises the
    same ``ValueError``/``KeyError``/``TypeError``/``ArithmeticError`` as the
    legacy path.

    ``kernel`` selects the Layer 1 physiology kernel
    (:func:`app.sleep_model.literature.resolve_layer1_kernel`); ``None`` runs
    the default main kernel ``ump_vl2021``, whose fields are attached to every
    trajectory row on top of the untouched legacy compat fields. The
    comparison selections ``dbb84``/``ba99``/``pr07`` attach their own
    documented per-row fields instead. The unclipped trajectory from the
    knowledge cutoff (forecast) or window start (retrospective) is returned as
    ``full_trace``; ``trace`` remains clipped to the evaluation window.

    ``melatonin_doses`` (optional list of ``{'time_utc', 'dose_mg'}``) enables
    the exogenous-melatonin chronobiotic phase channel: the Breslow13 oral
    doses shift the component oscillator's phase, the per-row shift is added
    to the kernel's ``delta_phi`` (driving SOL, natural duration, truncation
    gap and cliff margins), rows carry ``melatonin_phase_shift_hours``, and
    the result carries ``exogenous_melatonin`` (summary + per-row shifts).
    Only the chronobiotic phase shift is modeled -- never an acute hypnotic
    effect, and doses are never recommended. ``melatonin_config`` is the
    optional melatonin parameter override consumed by that channel.
    """
    now=dt(snapshot['now_utc']);start=dt(start_utc or now);end=dt(end_utc or snapshot['horizon_end_utc'])
    if end<=start or mode not in ('forecast','retrospective'):
        raise ValueError('invalid evaluation bounds or mode')
    if mode=='forecast' and start<now:
        raise ValueError('forecast window precedes knowledge cutoff')
    if mode=='retrospective' and end>now:
        raise ValueError('retrospective end exceeds knowledge cutoff')
    kernel = resolve_layer1_kernel(kernel)
    snap,blocks,assumptions=normalize(snapshot,blocks,now)
    actual=[dict(e,source='observed') for e in snap['events'] if e['kind']=='sleep_actual']
    state,initialization=build_state(snap,now if mode=='forecast' else start,config,checkpoint=snapshot.get('model_checkpoint'))
    if mode=='forecast':
        # Current sessions extend from observed sleep, without charging another latency.
        effective=deepcopy(blocks)
        for session in snap.get('sessions',{}).values():
            if session.get('actual_end_utc') is None:
                bound=dt(session['expected_end_utc'])
                effective=[b for b in effective if b['id']!=session.get('planned_block_id')]
                if bound>now:
                    effective.append({'id':'ongoing-'+session['id'],'start_utc':stamp(now-timedelta(minutes=config['latency_minutes'])),
                                      'end_utc':stamp(min(bound,end)),'role':'main','parent_sleep_episode_id':session['id']})
        predicted=forecast_sleep(effective,config)
        sleeps=predicted
        simstart=now
        history=False
    else:
        predicted=[];sleeps=actual;simstart=start;history=True
    markers=[dt(m['time_utc']) for m in snap.get('task_markers',[]) if simstart<=dt(m['time_utc'])<end]
    trace,final=simulate(state,simstart,end,sleeps,snap['events'],snap['profile'],config,history=history,markers=markers+[start])
    # The unclipped trajectory keeps every row from the simulation start, so
    # phase consumers can match oscillator states at instants before a clipped
    # evaluation window.
    full_trace=trace
    exogenous=None
    if melatonin_doses:
        exogenous=_exogenous_melatonin_channel(full_trace, snap, melatonin_doses, melatonin_config, config)
    if kernel=='ump_vl2021':
        _annotate_ump(full_trace, actual, snap['profile'], config,
                      melatonin_shifts=exogenous['phase_shift_hours'] if exogenous else None)
    elif kernel in ('dbb84','ba99'):
        _annotate_thresholds(full_trace, 'dbb84_original' if kernel=='dbb84' else 'ba99_revised')
    elif kernel=='pr07':
        _annotate_pr07(full_trace)
    trace=[p for p in trace if dt(p['time_utc'])>=start]
    # Retrospective metrics use assumed-history segments too, but expose actual separately.
    measured_sleeps=sleeps
    if mode=='retrospective':
        pieces=[]
        for p,q in zip(trace,trace[1:]):
            if p['asleep']:pieces.append({'id':'effective-'+p['time_utc'],'start_utc':p['time_utc'],'end_utc':q['time_utc']})
        measured_sleeps=[{'id':f'effective-{i}','start_utc':stamp(a),'end_utc':stamp(b)} for i,(a,b) in enumerate(merge(interval(e) for e in pieces))]
    result = {'now':now,'start':start,'end':end,'mode':mode,'snapshot':snap,'blocks':blocks,
              'assumptions':assumptions,'actual':actual,'predicted':predicted,'sleeps':sleeps,
              'measured_sleeps':measured_sleeps,'state':state,'initialization':initialization,
              'trace':trace,'full_trace':full_trace,'physiology_kernel':kernel,'final':final}
    if exogenous is not None:
        result['exogenous_melatonin'] = exogenous
    return result
