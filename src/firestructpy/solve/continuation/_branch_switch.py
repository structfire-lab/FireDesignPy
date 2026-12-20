"""Provisional conservative simple-branch injection, without state publication.

Origin: ADR-008 PT-0 R01a review record (mode injection). Riks (1979),
DOI:10.1016/0020-7683(79)90081-7, Figs. 9, 10, 12, 13, motivates the
separation of critical-point diagnosis and branch following. The rank screen,
coordinate constraint and seeded bordered Newton below are independent designs,
not a reproduction of the paper's branch-switch algorithm.

Restricted to fixed proportional loads, symmetric scaled tangents, an already
located equilibrium with one null mode, and a user-selected coordinate/sign.
A rank screen identifies a candidate, not a proof of a bifurcation or stability.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np

from ..continuation._continuation_core import (
    CONTROL_TOL,
    MAX_BACKTRACKS,
    MAX_CORRECTIONS,
    MAX_DOF,
    RESIDUAL_TOL,
    ContinuationFailure,
    ContinuationStep,
    ContinuationTrial,
    _border,
    _immutable,
    _matrix,
    _scalar,
    _solve,
    _vector,
)

# Development-only dimensionless screening thresholds, not registered tolerances.
RANK_REL_TOL = 1e-10
SYMMETRY_TOL = 1e-12
LOAD_PROJECTION_TOL = 1e-8
MODE_COMPONENT_MIN = 1e-3
MIN_INJECTION = 1e-4
MAX_INJECTION = 0.05


@dataclass(frozen=True, slots=True)
class SimpleBranchCandidate:
    mode: np.ndarray
    null_ratio: float
    next_ratio: float
    load_projection: float
    primary_control_projection: float
    control_index: int


def _evaluate(evaluate, coordinates, factor, reference_load):
    trial = evaluate(_immutable(coordinates))
    if type(trial) is not ContinuationTrial:
        raise ValueError('branch callback must return ContinuationTrial')
    size = len(coordinates)
    internal = _vector(trial.internal, size, 'internal')
    tangent = _matrix(trial.tangent, size)
    residual = internal - factor * reference_load
    if not np.isfinite(residual).all():
        raise ContinuationFailure('NONFINITE_RESIDUAL')
    return ContinuationTrial(_immutable(internal), tangent, trial.payload), residual


def diagnose_simple_branch(evaluate, coordinates, load_factor, reference_load, control_index):
    """Screen a supplied critical equilibrium; never locate or switch automatically."""
    size = np.asarray(coordinates).size
    if not 2 <= size <= MAX_DOF:
        raise ValueError('branch diagnostic requires 2 to 128 coordinates')
    coordinates = _vector(coordinates, size, 'coordinates')
    factor = _scalar(load_factor, 'load_factor')
    p = _vector(reference_load, size, 'reference_load')
    if type(control_index) is not int or not 0 <= control_index < size:
        raise ValueError('invalid control_index')
    norm_p = np.linalg.norm(p)
    if not np.isfinite(norm_p) or norm_p == 0:
        raise ValueError('reference_load must be nonzero')
    trial, residual = _evaluate(evaluate, coordinates, factor, p)
    if np.linalg.norm(residual, np.inf) > RESIDUAL_TOL:
        raise ContinuationFailure('BRANCH_PARENT_NOT_EQUILIBRATED')
    matrix = trial.tangent.toarray()
    norm_k = np.linalg.norm(matrix, 2)
    if not np.isfinite(norm_k) or norm_k == 0:
        raise ContinuationFailure('BRANCH_NULLITY')
    if np.linalg.norm(matrix - matrix.T, 2) > SYMMETRY_TOL * norm_k:
        raise ContinuationFailure('BRANCH_NONSYMMETRIC_TANGENT')
    # Do not symmetrize the equilibrium Jacobian. SVD gives both null spaces.
    left, singular, right = np.linalg.svd(matrix)
    ratios = singular / singular[0]
    if sum(ratios <= RANK_REL_TOL) != 1:
        raise ContinuationFailure('BRANCH_NULLITY')
    projection = abs(float(left[:, -1] @ p)) / norm_p
    if projection > LOAD_PROJECTION_TOL:
        raise ContinuationFailure('BRANCH_LOAD_TRANSVERSAL_FOLD')
    mode = right[-1].copy()
    if abs(mode[control_index]) < MODE_COMPONENT_MIN:
        raise ContinuationFailure('BRANCH_CONTROL_MODE_COMPONENT')
    if mode[control_index] < 0:
        mode *= -1
    # A selected coordinate must distinguish the branch from primary load motion.
    primary = right[:-1].T @ ((left[:, :-1].T @ p) / singular[:-1])
    primary_projection = abs(float(primary[control_index])) / max(1.0, np.linalg.norm(primary))
    if primary_projection > LOAD_PROJECTION_TOL:
        raise ContinuationFailure('BRANCH_CONTROL_PRIMARY_MOTION')
    return SimpleBranchCandidate(
        _immutable(mode),
        float(ratios[-1]),
        float(ratios[-2]),
        projection,
        primary_projection,
        control_index,
    )


def inject_simple_branch(
    evaluate,
    coordinates,
    load_factor,
    reference_load,
    control_index,
    signed_increment,
    *,
    max_corrections=MAX_CORRECTIONS,
):
    """Seed one signed mode and correct at a nonzero selected-coordinate increment.

    No Newton predictor is solved at the singular parent. Every evaluation uses
    the caller's fixed parent chart. No cutback, publication or hidden retry.
    """
    increment = _scalar(signed_increment, 'signed_increment')
    if not MIN_INJECTION <= abs(increment) <= MAX_INJECTION:
        raise ValueError('injection outside provisional scaled range')
    if type(max_corrections) is not int or not 0 <= max_corrections <= MAX_CORRECTIONS:
        raise ValueError('invalid max_corrections')
    parent = _vector(coordinates, np.asarray(coordinates).size, 'coordinates')
    factor0 = _scalar(load_factor, 'load_factor')
    p = _vector(reference_load, len(parent), 'reference_load')
    candidate = diagnose_simple_branch(evaluate, parent, factor0, p, control_index)
    seed = candidate.mode * (increment / candidate.mode[control_index])
    point, factor = parent + seed, factor0
    row = np.zeros(len(parent) + 1)
    row[control_index] = 1.0
    evaluations = 1  # diagnosis

    def at(z, f):
        nonlocal evaluations
        evaluations += 1
        return _evaluate(evaluate, z, f, p)

    trial, residual = at(point, factor)
    for corrections in range(max_corrections + 1):
        error = float(point[control_index] - parent[control_index] - increment)
        norm = float(np.linalg.norm(residual, np.inf))
        matrix = _border(trial.tangent, p, row)
        if norm <= RESIDUAL_TOL and abs(error) <= CONTROL_TOL:
            _solve(matrix, np.zeros(len(row)))
            secant = np.r_[point - parent, factor - factor0]
            if float(candidate.mode @ secant[:-1]) * increment <= 0 or abs(
                secant[control_index]
            ) < 0.5 * abs(increment):
                raise ContinuationFailure('BRANCH_INJECTION_DIRECTION')
            return ContinuationStep(
                _immutable(point),
                float(factor),
                _immutable(secant),
                trial,
                norm,
                abs(error),
                corrections,
                evaluations,
                increment,
                float(secant[control_index]),
                'FULL',
            )
        if corrections == max_corrections:
            raise ContinuationFailure('BRANCH_CORRECTION_LIMIT')
        correction = _solve(matrix, -np.r_[residual, error])
        merit = max(norm, abs(error))
        for backtrack in range(MAX_BACKTRACKS):
            fraction = 2.0 ** (-backtrack)
            z = point + fraction * correction[:-1]
            f = factor + fraction * correction[-1]
            next_trial, next_residual = at(z, f)
            next_error = z[control_index] - parent[control_index] - increment
            if max(np.linalg.norm(next_residual, np.inf), abs(next_error)) < merit:
                point, factor, trial, residual = z, f, next_trial, next_residual
                break
        else:
            raise ContinuationFailure('BRANCH_LINE_SEARCH_EXHAUSTED')
    raise AssertionError('unreachable branch correction exit')
