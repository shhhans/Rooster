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


def configuration(overrides=None):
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
    return result


PHYSIOLOGICAL_DEFAULTS = deepcopy(DEFAULTS)


def physiological_configuration(overrides=None):
    """Resolve physiological parameters only; policy keys are explicit errors.

    Validation rules match ``configuration()``.
    """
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
    return result


def compatibility_configuration(physiological):
    """Validate and copy a fully resolved physiological configuration."""
    if not isinstance(physiological, dict) or set(physiological) != set(PHYSIOLOGICAL_DEFAULTS):
        raise ValueError('compatibility configuration requires a resolved physiological configuration')
    return configuration(physiological)
