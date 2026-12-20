"""Bounded numerical cutback, without publication or implicit path subdivision.

Origin: adaptive step concept, Crisfield (1981), pp. 56-57,
doi:10.1016/0045-7949(81)90108-5; Kadapa (2021),
doi:10.1016/j.engstruct.2020.111755, continuation strategy.
Halving, eligible failure codes and retry caps are independent choices,
not transcribed paper parameters or the Kadapa extrapolated predictor.
Each attempt uses the same caller-owned parent and scale. Only a successful
numerical trial is returned; integrity and rank failures are not retried.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

from ..continuation._continuation_core import ContinuationFailure, _scalar

_RETRYABLE = frozenset(('CORRECTION_LIMIT', 'LINE_SEARCH_EXHAUSTED', 'ROTATION_CHART_DOMAIN'))


@dataclass(frozen=True, slots=True)
class ContinuationAttempt:
    increment: float
    status: str


class CutbackExhausted(ContinuationFailure):
    def __init__(self, attempts):
        super().__init__('CUTBACK_EXHAUSTED')
        self.attempts = tuple(attempts)


def solve_with_cutback(solve, increment, *, max_cutbacks=0):
    """Return (trial, attempts); at most one accepted point, no hidden substeps."""
    increment = _scalar(increment, 'increment')
    if increment == 0:
        raise ValueError('increment must be nonzero')
    if type(max_cutbacks) is not int or not 0 <= max_cutbacks <= 8:
        raise ValueError('max_cutbacks must be an integer from 0 to 8')
    attempts = []
    for cut in range(max_cutbacks + 1):
        value = increment * (0.5**cut)
        if value == 0:
            raise CutbackExhausted(attempts)
        try:
            trial = solve(value)
        except ContinuationFailure as exc:
            reason = str(exc)
            if reason not in _RETRYABLE or max_cutbacks == 0:
                raise
            attempts.append(ContinuationAttempt(value, reason))
            if cut == max_cutbacks:
                raise CutbackExhausted(attempts) from exc
        else:
            attempts.append(ContinuationAttempt(value, 'CONVERGED'))
            return trial, tuple(attempts)
    raise AssertionError('unreachable cutback loop')
