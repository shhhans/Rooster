"""Shared sleep opportunity arithmetic for the gate and sensitivity view."""


def realized_sleep_hours(planned_hours: float, sol_minutes: float,
                         natural_hours: float | None) -> float:
    """Deduct latency once and cap by the caller's supplied natural duration."""
    available = max(0.0, planned_hours - sol_minutes / 60.0)
    return min(available, natural_hours) if natural_hours is not None else available
