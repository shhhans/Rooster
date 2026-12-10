"""Pure physiological pipeline used by the public model API."""
from copy import deepcopy
from datetime import timedelta
from .normalize import normalize, dt, stamp, interval, merge
from .initialization import build_state
from .simulation import simulate
from .sleep_forecast import forecast_sleep
from .literature import (advance_ump, alertness_impairment, circadian_phase_offset_hours,
                         compare_models, dbb84_feasibility, entrained_baseline,
                         local_clock_hours, resolve_layer1_kernel, sleep_latency_minutes,
                         state_from_sleep_history)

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


def _annotate_ump(trace, observed_sleep, profile, config):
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
    """
    if not trace:
        return
    home_timezone = profile.get('home_timezone', 'UTC')
    baseline = entrained_baseline(profile, config)
    state = state_from_sleep_history([interval(record) for record in observed_sleep],
                                     anchor_utc=dt(trace[0]['time_utc']))
    previous = None
    for row in trace:
        instant = dt(row['time_utc'])
        if previous is not None:
            state = advance_ump(state, (instant - dt(previous['time_utc'])).total_seconds() / 3600.0,
                                asleep=bool(previous['asleep']))
        offset = None
        if row.get('amplitude') is not None and row['amplitude'] >= 1e-3:
            try:
                offset = circadian_phase_offset_hours(
                    row['x'], row['xc'], instant, home_timezone=home_timezone,
                    baseline=baseline)
            except ValueError:
                offset = None
        clock = local_clock_hours(instant, home_timezone=home_timezone)
        phase = offset if offset is not None else 0.0
        row['ump_S_ms'] = state[0]
        row['ump_debt'] = state[1]
        row['ump_phase_offset_hours'] = offset
        row['ump_alertness_ms'] = alertness_impairment(state[0], state[1], clock,
                                                       phase_offset_hours=phase)
        row['ump_sol_min'] = sleep_latency_minutes(state, clock_hours=clock,
                                                   phase_offset_hours=phase)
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


def run(snapshot, blocks, *, start_utc=None, end_utc=None, mode='forecast', config=None,
        kernel=None):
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
    if kernel=='ump_vl2021':
        _annotate_ump(full_trace, actual, snap['profile'], config)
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
    return {'now':now,'start':start,'end':end,'mode':mode,'snapshot':snap,'blocks':blocks,
            'assumptions':assumptions,'actual':actual,'predicted':predicted,'sleeps':sleeps,
            'measured_sleeps':measured_sleeps,'state':state,'initialization':initialization,
            'trace':trace,'full_trace':full_trace,'physiology_kernel':kernel,'final':final}
