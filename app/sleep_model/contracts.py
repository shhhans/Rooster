"""Versioned, JSON serializable sleep-model contracts and resolved defaults."""
from copy import deepcopy
import hashlib
import json
import math

VERSION = 'rooster-sleep-core-v2.1.0'
DEFAULTS = {
    'tau_w': 18.2, 'tau_s': 4.2, 'max_step_minutes': 15.0,
    'rtol': 1e-8, 'atol': 1e-10, 'inertia_hours': .5,
    'light_factor': 1., 'latency_minutes': 0., 'early_minutes': 0.,
}
SCENARIOS = {
    'nominal': {}, 'latency_low': {'latency_minutes': 5.},
    'sleep_disrupted': {'latency_minutes': 30., 'early_minutes': 30.},
    'light_dim': {'light_factor': .5}, 'light_bright': {'light_factor': 2.},
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _sleep_inertia_flag(overrides):
    """Split the optional Layer 1 sleep-inertia flag off an override mapping.

    The flag is an explicit opt-in: when absent or False it adds no key to the
    resolved configuration, which keeps the default configuration dict, config
    hashes and every flag-off output byte-identical to the pre-overlay model.
    """
    if not isinstance(overrides, dict) or 'enable_sleep_inertia' not in overrides:
        return overrides, False
    flag = overrides['enable_sleep_inertia']
    if not isinstance(flag, bool):
        raise ValueError('enable_sleep_inertia must be boolean')
    return ({key: value for key, value in overrides.items()
             if key != 'enable_sleep_inertia'}, flag)


def configuration(overrides=None):
    overrides, sleep_inertia = _sleep_inertia_flag(overrides)
    result = deepcopy(DEFAULTS)
    if overrides:
        unknown = set(overrides) - set(result)
        if unknown:
            raise ValueError('unknown model parameters: ' + ','.join(sorted(unknown)))
        result.update(overrides)
    for key in ('tau_w', 'tau_s', 'max_step_minutes', 'rtol', 'atol', 'inertia_hours'):
        if not 0 < result[key] < float('inf'):
            raise ValueError('invalid positive parameter: ' + key)
    if any(not math.isfinite(result[k]) or result[k]<0 for k in ('latency_minutes','early_minutes','light_factor')):
        raise ValueError('negative input assumption')
    if sleep_inertia:
        result['enable_sleep_inertia'] = True
    return result


PHYSIOLOGICAL_DEFAULTS = deepcopy(DEFAULTS)


def physiological_configuration(overrides=None):
    """Resolve physiological parameters only; policy keys are explicit errors.

    Validation rules match ``configuration()``. ``enable_sleep_inertia`` is an
    optional boolean feature flag (default off, McCauley et al. 2024 dynamic
    sleep inertia overlay); when False or omitted it is not stored in the
    resolved dict so default hashes stay byte-identical to the pre-overlay
    model.
    """
    overrides, sleep_inertia = _sleep_inertia_flag(overrides)
    result = deepcopy(PHYSIOLOGICAL_DEFAULTS)
    if overrides:
        unknown = set(overrides) - set(result)
        if unknown:
            raise ValueError('unknown physiological parameters: ' + ','.join(sorted(unknown)))
        result.update(overrides)
    for key in ('tau_w', 'tau_s', 'max_step_minutes', 'rtol', 'atol', 'inertia_hours'):
        if not 0 < result[key] < float('inf'):
            raise ValueError('invalid positive parameter: ' + key)
    if any(not math.isfinite(result[k]) or result[k] < 0 for k in ('latency_minutes', 'early_minutes', 'light_factor')):
        raise ValueError('negative input assumption')
    if sleep_inertia:
        result['enable_sleep_inertia'] = True
    return result


def compatibility_configuration(physiological):
    """Validate and copy a fully resolved physiological configuration.

    The optional ``enable_sleep_inertia`` flag (only present when enabled) is
    validated and carried through; its absence leaves the compatibility config
    byte-identical to the pre-overlay default.
    """
    if not isinstance(physiological, dict):
        raise ValueError('compatibility configuration requires a resolved physiological configuration')
    sleep_inertia = physiological.get('enable_sleep_inertia', False)
    if 'enable_sleep_inertia' in physiological and not isinstance(sleep_inertia, bool):
        raise ValueError('enable_sleep_inertia must be boolean')
    base = {key: value for key, value in physiological.items()
            if key != 'enable_sleep_inertia'}
    if set(base) != set(PHYSIOLOGICAL_DEFAULTS):
        raise ValueError('compatibility configuration requires a resolved physiological configuration')
    resolved = configuration(base)
    if sleep_inertia:
        resolved['enable_sleep_inertia'] = True
    return resolved
