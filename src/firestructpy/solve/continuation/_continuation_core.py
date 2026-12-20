"""Private dimensionless continuation core for manufactured development tests.

Symbols: z = scaled generalized coordinates (n_dof,), p = scaled reference load,
K = scaled internal-force Jacobian (n_dof, n_dof), load_factor = scalar lambda.
All scales and material parent state belong to the caller and remain fixed.
Origin: ADR-008 PT-0 R01a review record; provisional, not the full PT contract.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_matrix, issparse
from scipy.sparse.linalg import splu

from structdesignpy.solvers.continuation_border import bordered_tangent as _border

MAX_DOF = 128
MAX_CORRECTIONS = 30
MAX_BACKTRACKS = 16
RESIDUAL_TOL = 1e-10
CONTROL_TOL = 1e-10
CONDITION_LIMIT = 1e12
EPS = np.finfo(np.float64).eps


class ContinuationFailure(RuntimeError):
    """A numerical failure; does not establish physical collapse."""


@dataclass(frozen=True, slots=True)
class ContinuationTrial:
    """Scaled internal force and Jacobian, without a state publication operation."""

    internal: np.ndarray
    tangent: object
    payload: object = None


@dataclass(frozen=True, slots=True)
class ContinuationResidualTrial:
    """Scaled total residual, its coordinate Jacobian and minus its load derivative."""

    residual: np.ndarray
    tangent: object
    load_direction: np.ndarray
    payload: object = None


@dataclass(frozen=True, slots=True)
class ContinuationStep:
    """One converged point; coordinates and secant are immutable snapshots."""

    coordinates: np.ndarray
    load_factor: float
    secant: np.ndarray
    trial: ContinuationTrial | ContinuationResidualTrial
    residual_norm: float
    control_error: float
    corrections: int
    evaluations: int
    requested_increment: float
    achieved_increment: float
    status: str


Evaluator = (
    Callable[[np.ndarray], ContinuationTrial]
    | Callable[[np.ndarray, float], ContinuationResidualTrial]
)


def _vector(values: object, size: int, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != (size,) or array.dtype.kind not in 'fiu':
        raise ValueError(f'{name} requires a real vector of length {size}')
    array = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must be finite')
    return array


def _immutable(array: np.ndarray) -> np.ndarray:
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def _scalar(value: object, name: str) -> float:
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in 'fiu':
        raise ValueError(f'{name} requires a real scalar')
    result = float(array)
    if not np.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _matrix(values: object, size: int) -> csc_matrix:
    array = values if issparse(values) else np.asarray(values)
    if array.shape != (size, size) or array.dtype.kind not in 'fiu':
        raise ValueError('tangent must be a real square matrix matching the coordinates')
    matrix = csc_matrix(array, dtype=np.float64, copy=True)
    matrix.sum_duplicates()
    if not np.isfinite(matrix.data).all():
        raise ValueError('tangent must be finite')
    return matrix


def _solve(matrix: csc_matrix, rhs: np.ndarray) -> np.ndarray:
    # The prototype cap makes a dense SVD diagnostic inexpensive; production must not use it.
    singular = np.linalg.svd(matrix.toarray(), compute_uv=False)
    size = matrix.shape[0]
    floor = 64 * EPS * size
    if (
        not np.isfinite(singular).all()
        or singular[0] <= 0
        or singular[-1] <= floor * singular[0]
        or singular[-1] * CONDITION_LIMIT < singular[0]
    ):
        raise ContinuationFailure('BORDER_RANK_OR_CONDITION')
    try:
        factorization = splu(matrix)
        correction = factorization.solve(rhs)
    except RuntimeError as exc:
        raise ContinuationFailure('BORDER_FACTORIZATION') from exc
    # A one-coordinate control equation can be restored directly after the LU solve.
    # In particular, a zero RHS must give an exact zero in that coordinate, not an
    # O(eps) value whose componentwise backward error is one. Recheck ALL rows.
    control_row = matrix.getrow(size - 1).tocsr()
    control_row.eliminate_zeros()
    # Iterative refinement uses the same factorization and does not change the tolerance.
    for refinement in range(4):
        if control_row.nnz == 1:
            index = control_row.indices[0]
            correction[index] = rhs[-1] / control_row.data[0]
        residual = rhs - matrix @ correction
        error = np.abs(residual)
        scale = np.abs(matrix) @ np.abs(correction) + np.abs(rhs)
        if (
            not np.isfinite(correction).all()
            or not np.isfinite(error).all()
            or not np.isfinite(scale).all()
        ):
            raise ContinuationFailure('BORDER_BACKWARD_ERROR')
        if np.all(error <= floor * scale):
            return correction
        if refinement < 3:
            correction += factorization.solve(residual)
    raise ContinuationFailure('BORDER_BACKWARD_ERROR')


def _run(
    evaluate: Evaluator,
    parent_coordinates: np.ndarray,
    parent_load_factor: float,
    reference_load: np.ndarray,
    increment: float,
    control: np.ndarray | None,
    previous_secant: np.ndarray | None,
    initial_load_sign: int,
    max_corrections: int,
    normal_plane: bool = False,
    variable_load: bool = False,
    factor_control: bool = False,
) -> ContinuationStep:
    source = np.asarray(parent_coordinates)
    if source.ndim != 1 or not 1 <= source.size <= MAX_DOF:
        raise ValueError(f'prototype requires 1..{MAX_DOF} coordinates')
    size = source.size
    parent = _vector(source, size, 'parent_coordinates')
    p = _vector(reference_load, size, 'reference_load')
    parent_factor = _scalar(parent_load_factor, 'parent_load_factor')
    increment = _scalar(increment, 'increment')
    if not np.any(p) or increment == 0:
        raise ValueError('reference load and requested increment must be nonzero')
    if type(max_corrections) is not int or not 0 <= max_corrections <= MAX_CORRECTIONS:
        raise ValueError('invalid correction budget')
    arc_length = control is None and not factor_control
    if factor_control:
        orientation = np.r_[np.zeros(size), 1.0]
    elif arc_length:
        if increment <= 0:
            raise ValueError('radius must be positive')
        if type(initial_load_sign) is not int or initial_load_sign not in (-1, 1):
            raise ValueError('initial_load_sign must be -1 or +1')
        orientation = np.r_[np.zeros(size), float(initial_load_sign)]
        if previous_secant is not None:
            orientation = _vector(previous_secant, size + 1, 'previous_secant')
            norm = np.linalg.norm(orientation)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError('previous_secant must have a finite nonzero norm')
            orientation /= norm
    else:
        control = _vector(control, size, 'control')
        if not np.any(control):
            raise ValueError('control must be nonzero')
        orientation = np.r_[control, 0.0]
    if type(variable_load) is not bool:
        raise ValueError("variable_load must be bool")
    evaluations = 0

    def trial_at(point: np.ndarray, load_factor: float):
        nonlocal evaluations
        if not np.isfinite(point).all() or not np.isfinite(load_factor):
            raise ContinuationFailure('NONFINITE_TRIAL')
        evaluations += 1
        if variable_load:
            trial = evaluate(_immutable(point), load_factor)
            if type(trial) is not ContinuationResidualTrial:
                raise ValueError('variable callback must return ContinuationResidualTrial')
            residual = _vector(trial.residual, size, 'residual')
            tangent = _matrix(trial.tangent, size)
            direction = _vector(trial.load_direction, size, 'load_direction')
            snapshot = ContinuationResidualTrial(
                _immutable(residual),
                tangent.copy(),
                _immutable(direction),
                trial.payload,
            )
            return snapshot, residual, tangent, direction
        trial = evaluate(_immutable(point))
        if type(trial) is not ContinuationTrial:
            raise ValueError('callback must return ContinuationTrial')
        internal = _vector(trial.internal, size, 'internal')
        tangent = _matrix(trial.tangent, size)
        residual = internal - load_factor * p
        if not np.isfinite(residual).all():
            raise ContinuationFailure('NONFINITE_RESIDUAL')
        snapshot = ContinuationTrial(_immutable(internal), tangent.copy(), trial.payload)
        return snapshot, residual, tangent, p

    plane_normal = None

    def constraint(point: np.ndarray, load_factor: float):
        delta = point - parent
        if factor_control:
            error = load_factor - parent_factor - increment
            row = orientation
        elif normal_plane:
            # Riks (1979), Eq. (3.4), Eqs. (3.16)-(3.19),
            # doi:10.1016/0020-7683(79)90081-7. Fixed scaled parent-normal plane.
            error = float(plane_normal @ np.r_[delta, load_factor - parent_factor] - increment)
            row = plane_normal
        elif arc_length:
            # Crisfield (1981), pp. 56-57, doi:10.1016/0045-7949(81)90108-5:
            # cylindrical displacement constraint only. Full bordered Newton is
            # independent; no original quadratic root selection is reproduced.
            # Divide by radius before dot products to avoid unnecessarily large squares.
            scaled = delta / increment
            error = 0.5 * (float(scaled @ scaled) - 1.0)
            row = np.r_[scaled / increment, 0.0]
        else:
            error = float(control @ delta - increment)
            row = orientation
        if not np.isfinite(error) or not np.isfinite(row).all():
            raise ContinuationFailure('NONFINITE_CONTROL')
        return error, row

    _, residual, tangent, direction_load = trial_at(parent, parent_factor)
    if np.linalg.norm(residual, ord=np.inf) > RESIDUAL_TOL:
        raise ContinuationFailure('PARENT_NOT_EQUILIBRATED')
    direction = _solve(_border(tangent, direction_load, orientation), np.r_[np.zeros(size), 1.0])
    if normal_plane:
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm <= 0.0:
            raise ContinuationFailure('DEGENERATE_NORMAL_PLANE_DIRECTION')
        plane_normal = direction / norm
        direction = increment * plane_normal
    elif arc_length:
        norm = np.linalg.norm(direction[:-1])
        if not np.isfinite(norm) or norm <= 64 * EPS * np.linalg.norm(direction):
            raise ContinuationFailure('DEGENERATE_ARC_LENGTH_DIRECTION')
        direction *= increment / norm
    else:
        direction *= increment
    point = parent + direction[:-1]
    factor = parent_factor + direction[-1]
    trial, residual, tangent, direction_load = trial_at(point, factor)
    for corrections in range(max_corrections + 1):
        error, row = constraint(point, factor)
        residual_norm = float(np.linalg.norm(residual, ord=np.inf))
        # Validate the border even at a converged point; a bifurcation is not a success.
        matrix = _border(tangent, direction_load, row)
        if residual_norm <= RESIDUAL_TOL and abs(error) <= CONTROL_TOL:
            _solve(matrix, np.zeros(size + 1))
            secant = np.r_[point - parent, factor - parent_factor]
            if arc_length:
                projection = float(orientation @ secant)
                if projection <= 64 * EPS * np.linalg.norm(orientation) * np.linalg.norm(secant):
                    raise ContinuationFailure('REVERSED_OR_AMBIGUOUS_ARC_LENGTH_STEP')
            if factor_control:
                achieved = float(secant[-1])
            elif normal_plane:
                achieved = float(plane_normal @ secant)
            else:
                achieved = (
                    float(np.linalg.norm(secant[:-1]))
                    if arc_length
                    else float(control @ secant[:-1])
                )
            return ContinuationStep(
                _immutable(point),
                float(factor),
                _immutable(secant),
                trial,
                residual_norm,
                abs(error),
                corrections,
                evaluations,
                increment,
                achieved,
                'FULL',
            )
        if corrections == max_corrections:
            raise ContinuationFailure('CORRECTION_LIMIT')
        correction = _solve(matrix, -np.r_[residual, error])
        merit = max(residual_norm, abs(error))
        for backtrack in range(MAX_BACKTRACKS):
            fraction = 2.0 ** (-backtrack)
            candidate = point + fraction * correction[:-1]
            candidate_factor = factor + fraction * correction[-1]
            candidate_trial, candidate_residual, candidate_tangent, candidate_load = trial_at(
                candidate,
                candidate_factor,
            )
            candidate_error, _ = constraint(candidate, candidate_factor)
            candidate_merit = max(
                float(np.linalg.norm(candidate_residual, ord=np.inf)),
                abs(candidate_error),
            )
            if candidate_merit < merit:
                point, factor = candidate, candidate_factor
                trial, residual, tangent = candidate_trial, candidate_residual, candidate_tangent
                direction_load = candidate_load
                break
        else:
            raise ContinuationFailure('LINE_SEARCH_EXHAUSTED')
    raise AssertionError('unreachable correction loop exit')


def displacement_step(
    evaluate: Evaluator,
    parent_coordinates: np.ndarray,
    parent_load_factor: float,
    reference_load: np.ndarray,
    control: np.ndarray,
    target_increment: float,
    *,
    max_corrections: int = MAX_CORRECTIONS,
    variable_load: bool = False,
) -> ContinuationStep:
    """Follow one signed displacement increment using a bordered Newton system.

    With variable_load=True, evaluate(z, factor) returns total residual, its
    coordinate tangent and minus its factor derivative. Otherwise the original
    internal-force callback and fixed reference vector are used.
    """
    return _run(
        evaluate,
        parent_coordinates,
        parent_load_factor,
        reference_load,
        target_increment,
        control,
        None,
        1,
        max_corrections,
        variable_load=variable_load,
    )


def arc_length_step(
    evaluate: Evaluator,
    parent_coordinates: np.ndarray,
    parent_load_factor: float,
    reference_load: np.ndarray,
    radius: float,
    *,
    previous_secant: np.ndarray | None = None,
    initial_load_sign: int = 1,
    max_corrections: int = MAX_CORRECTIONS,
    variable_load: bool = False,
) -> ContinuationStep:
    """Follow one cylindrical arc-length step; no automatic retries or publication."""
    return _run(
        evaluate,
        parent_coordinates,
        parent_load_factor,
        reference_load,
        radius,
        None,
        previous_secant,
        initial_load_sign,
        max_corrections,
        variable_load=variable_load,
    )


def normal_plane_step(
    evaluate: Evaluator,
    parent_coordinates: np.ndarray,
    parent_load_factor: float,
    reference_load: np.ndarray,
    increment: float,
    *,
    previous_secant: np.ndarray | None = None,
    initial_load_sign: int = 1,
    max_corrections: int = MAX_CORRECTIONS,
    variable_load: bool = False,
) -> ContinuationStep:
    """One normal-plane step in scaled coordinate/load space (Riks 1979, Eq. 3.4).

    The plane is fixed normal to the oriented parent tangent, not a sphere.
    The increment is its signed distance (positive); not exact curve arc length.
    Uses the same bordered Newton checks and provisional 128-coordinate limit.
    Origin: doi:10.1016/0020-7683(79)90081-7, sections 3.1--3.4.
    """
    return _run(
        evaluate,
        parent_coordinates,
        parent_load_factor,
        reference_load,
        increment,
        None,
        previous_secant,
        initial_load_sign,
        max_corrections,
        normal_plane=True,
        variable_load=variable_load,
    )


def load_factor_step(
    evaluate: Evaluator,
    parent_coordinates: np.ndarray,
    parent_load_factor: float,
    reference_load: np.ndarray,
    increment: float,
    *,
    max_corrections: int = MAX_CORRECTIONS,
    variable_load: bool = False,
) -> ContinuationStep:
    """One signed proportional load-factor increment, using the same bordered checks."""
    return _run(
        evaluate,
        parent_coordinates,
        parent_load_factor,
        reference_load,
        increment,
        None,
        None,
        1,
        max_corrections,
        variable_load=variable_load,
        factor_control=True,
    )
