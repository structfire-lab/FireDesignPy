"""Transactional local Mixed section paths; not global solver orchestration.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

# Internal algorithm reference: docs/MIXED_PATH_SCOPE.md (transactional bisection).
import math
from dataclasses import dataclass

import numpy as np

from ..enriched_section3d import _positive, _vector
from ..force_based_section3d import ForceBasedFailure, ForceBasedSectionElement, ForceBasedState
from ..mixed.section3d import MixedSectionResponse, evaluate_mixed


@dataclass(frozen=True, slots=True, eq=False)
class MixedPathState:
    material_state: ForceBasedState
    _deformation: bytes
    _load: bytes

    @property
    def basic_deformation(self):
        return np.frombuffer(self._deformation, dtype=np.float64)

    @property
    def force_local_N_m(self):
        return np.frombuffer(self._load, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class MixedPathAttempt:
    start_fraction: float
    end_fraction: float
    depth: int
    status: str


@dataclass(frozen=True, slots=True, eq=False)
class MixedPathLeaf:
    start_fraction: float
    end_fraction: float
    dt_s: float
    state: MixedPathState
    response: MixedSectionResponse


@dataclass(frozen=True, slots=True, eq=False)
class MixedPathResult:
    base_state: MixedPathState
    final_state: MixedPathState
    leaves: tuple[MixedPathLeaf, ...]
    attempts: tuple[MixedPathAttempt, ...]


class MixedPathFailure(ForceBasedFailure):
    """Only diagnostic attempts are exposed; no partial material state."""

    def __init__(self, reason, attempts):
        super().__init__(reason)
        self.attempts = tuple(attempts)


def initialize_mixed_path(element):
    if type(element) is not ForceBasedSectionElement:
        raise ValueError('exact research element required')
    return MixedPathState(element.initialize_state(), np.zeros(7).tobytes(), np.zeros(3).tobytes())


def advance_mixed_path(
    element,
    parent,
    basic_deformation,
    force_local_N_m,
    *,
    dt_s,
    max_depth=8,
    max_attempts=511,
    max_iterations=50,
):
    """Bisect local displacement/load targets; publish only complete successful path."""
    if type(element) is not ForceBasedSectionElement or type(parent) is not MixedPathState:
        raise ValueError('exact research element and path state required')
    element._validate(parent.material_state)
    if (
        type(parent._deformation) is not bytes
        or len(parent._deformation) != 56
        or type(parent._load) is not bytes
        or len(parent._load) != 24
    ):
        raise ValueError('invalid path coordinates')
    start_d = _vector(parent.basic_deformation, 7, 'parent deformation')
    start_q = _vector(parent.force_local_N_m, 3, 'parent load')
    d = _vector(basic_deformation, 7, 'basic_deformation')
    q = _vector(force_local_N_m, 3, 'force_local_N_m')
    duration = _positive(dt_s, 'dt_s')
    for val, lo, hi in ((max_depth, 0, 8), (max_attempts, 1, 511), (max_iterations, 1, 100)):
        if type(val) is not int or not lo <= val <= hi:
            raise ValueError('invalid mixed path policy')
    if duration * 2.0 ** (-max_depth) == 0.0:
        raise ValueError('substep duration underflows')
    if not np.isfinite(d - start_d).all() or not np.isfinite(q - start_q).all():
        raise ValueError('nonfinite target increment')
    attempts, leaves = [], []
    retry = {'MIXED_LINE_SEARCH_EXHAUSTED', 'MIXED_ITERATION_LIMIT'}

    def visit(left, right, depth, state):
        if len(attempts) >= max_attempts:
            raise MixedPathFailure('MIXED_PATH_ATTEMPT_LIMIT', attempts)
        target_d = d if right == 1.0 else (1.0 - right) * start_d + right * d
        target_q = q if right == 1.0 else (1.0 - right) * start_q + right * q
        dt = duration * (right - left)
        if not math.isfinite(dt) or dt <= 0.0:
            raise MixedPathFailure('MIXED_PATH_INVALID_DURATION', attempts)
        try:
            result = evaluate_mixed(
                element,
                target_d,
                target_q,
                state.material_state,
                dt_s=dt,
                max_iterations=max_iterations,
            )
        except ForceBasedFailure as exc:
            reason = str(exc)
            attempts.append(MixedPathAttempt(left, right, depth, reason))
            if reason not in retry:
                raise MixedPathFailure(reason, attempts) from exc
            if depth == max_depth:
                raise MixedPathFailure('MIXED_PATH_DEPTH_LIMIT: ' + reason, attempts) from exc
            mid = (left + right) / 2.0
            middle = visit(left, mid, depth + 1, state)
            return visit(mid, right, depth + 1, middle)
        attempts.append(MixedPathAttempt(left, right, depth, 'PASS'))
        next_state = MixedPathState(result.trial_state, target_d.tobytes(), target_q.tobytes())
        leaves.append(MixedPathLeaf(left, right, dt, next_state, result))
        return next_state

    final = visit(0.0, 1.0, 0, parent)
    return MixedPathResult(parent, final, tuple(leaves), tuple(attempts))
