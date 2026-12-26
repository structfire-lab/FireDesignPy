"""Comparison of signed vertical responses. Seconds, mm and positive UP.

A crossing is a diagnostic of a recorded series, not a fire rating.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from math import isfinite
from numbers import Real
from statistics import fmean


class Status(StrEnum):
    ALREADY_AT_LIMIT = "already_at_limit"
    REACHED = "reached"
    NOT_REACHED = "not_reached"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class Crossing:
    status: Status
    time_s: float | None
    bracket_s: tuple[float, float] | None
    last_observed_s: float | None


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError("expected a finite real number")
    return float(x)


def index(pairs: Iterable[tuple[float, float]]) -> dict[float, float]:
    """Index unique observations, allowing unordered input."""
    data = {}
    for t, value in pairs:
        t = _number(t)
        if t < 0 or t in data:
            raise ValueError("negative or duplicate time")
        data[t] = _number(value)
    return data


def paired(measured, models):
    """Exact time intersection after preload. No interpolation or extrapolation."""
    models = list(models)
    if not models:
        raise ValueError("no models")
    keys = {t for t in index(measured.items()) if t > 0}
    for values in models:
        keys.intersection_update(index(values.items()))
    if not keys:
        raise ValueError("no common observations")
    return sorted(keys)


def scores(case, path, obs, model, times):
    """Signed errors are model minus observation at explicitly paired times."""
    times = [_number(t) for t in times]
    if not times or sorted(set(times)) != times or times[0] <= 0:
        raise ValueError("use ordered, unique times after preload")
    errors = [_number(_number(model[t]) - _number(obs[t])) for t in times]
    return {
        "case": case,
        "path": path,
        "n": len(errors),
        "first_s": times[0],
        "last_s": times[-1],
        "mae_mm": fmean(map(abs, errors)),
        "bias_mm": fmean(errors),
        "last_error_mm": errors[-1],
        "max_abs_mm": max(map(abs, errors)),
        "times_s": " ".join(map(str, times)),
    }


def crossing(
    data: Mapping[float, float], limit_mm: float, *, completed: bool
) -> Crossing:
    """First downward crossing of -limit_mm, using linear interpolation.

    Pass the actual solver completion flag. An observed crossing survives a later
    stop. A first sample at/below the threshold gives only an upper bound, so
    time_s stays None. Invalid inputs raise ValueError.
    """
    limit = _number(limit_mm)
    if limit <= 0 or type(completed) is not bool or not isinstance(data, Mapping):
        raise ValueError("expected a positive limit, completion flag and time mapping")
    values = index(data.items())
    if not values:
        if completed:
            raise ValueError("completed series requires observations")
        return Crossing(Status.INTERRUPTED, None, None, None)
    times = sorted(values)
    first, last = times[0], times[-1]
    if values[first] <= -limit:
        return Crossing(Status.ALREADY_AT_LIMIT, None, (first, first), last)
    for a, b in pairwise(times):
        if values[a] > -limit >= values[b]:
            fraction = (-limit - values[a]) / (values[b] - values[a])
            return Crossing(Status.REACHED, a + (b - a) * fraction, (a, b), last)
    status = Status.NOT_REACHED if completed else Status.INTERRUPTED
    return Crossing(status, None, None, last)
