"""Planning-owned surrogate scoring functions."""
import math


def burden(pressure, circadian, inertia, config):
    if circadian is None:
        return None
    if any(not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in (pressure, circadian, inertia)):
        raise ValueError('non-finite burden input')
    weights = config['burden_weights']
    return sum(w * value for w, value in zip(weights, (pressure, circadian, inertia)))


def penalty(value, config):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('non-finite penalty input')
    k, threshold = config['softness'], config['threshold']

    def softplus(x):
        v = (x - threshold) / k
        return k * (max(v, 0) + math.log1p(math.exp(-abs(v))))

    return (softplus(value) - softplus(0)) / (softplus(1) - softplus(0))
