"""Resolve planning policy independently from physiological parameters."""
from copy import deepcopy
import math

from app.sleep_model.contracts import (PHYSIOLOGICAL_DEFAULTS,
                                        physiological_configuration)

# Scoring, ranking and episode-count parameters belong to planning.
POLICY_KEYS = ('rank_weights', 'sleep_count_threshold', 'sleep_count_coefficient',
               'burden_weights', 'threshold', 'softness')

# Numeric types participate in configuration identity hashes.
POLICY_DEFAULTS = {
    'rank_weights': [.65, .20, .10, .05],
    'sleep_count_threshold': 4,
    'sleep_count_coefficient': 2.,
    'burden_weights': [.60, .25, .15],
    'threshold': .60,
    'softness': .05,
}


def _validate_count_parameters(policy):
    """Validate episode-count parameters."""
    if (not math.isfinite(policy['sleep_count_threshold']) or policy['sleep_count_threshold'] < 0
            or int(policy['sleep_count_threshold']) != policy['sleep_count_threshold']
            or not math.isfinite(policy['sleep_count_coefficient'])
            or policy['sleep_count_coefficient'] < 0):
        raise ValueError('invalid sleep count policy parameters')


def _validate_rank_weights(policy):
    """Validate ranking weights."""
    weights = policy['rank_weights']
    if (len(weights) != 4 or any(not math.isfinite(w) or w < 0 for w in weights)
            or abs(sum(weights) - 1) > 1e-10):
        raise ValueError('policy weights must be nonnegative and sum to one')


def policy_configuration(overrides=None):
    """Resolve and validate planning policy parameters."""
    result = deepcopy(POLICY_DEFAULTS)
    if overrides:
        unknown = set(overrides) - set(result)
        if unknown:
            raise ValueError('unknown policy parameters: ' + ','.join(sorted(unknown)))
        result.update(overrides)
    _validate_count_parameters(result)
    _validate_rank_weights(result)
    weights = result['burden_weights']
    if len(weights) != 3 or any(not math.isfinite(w) or w < 0 for w in weights) or abs(sum(weights) - 1) > 1e-10:
        raise ValueError('policy weights must be nonnegative and sum to one')
    if not math.isfinite(result['softness']) or result['softness'] <= 0:
        raise ValueError('invalid policy softness')
    if not math.isfinite(result['threshold']):
        raise ValueError('invalid policy threshold')
    return result


def public_planning_configuration(overrides=None):
    """Resolve physiology and policy through their respective validators."""
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(PHYSIOLOGICAL_DEFAULTS) - set(POLICY_DEFAULTS)
    if unknown:
        raise ValueError('unknown planning parameters: ' + ','.join(sorted(unknown)))
    physio = physiological_configuration({key: value for key, value in overrides.items()
                                          if key in PHYSIOLOGICAL_DEFAULTS})
    policy = policy_configuration({key: value for key, value in overrides.items()
                                   if key in POLICY_DEFAULTS})
    return physio, policy, {**physio, **policy}


def planning_configuration(overrides=None):
    """Resolve configuration as ``(physio, policy, full)``."""
    return public_planning_configuration(overrides)
