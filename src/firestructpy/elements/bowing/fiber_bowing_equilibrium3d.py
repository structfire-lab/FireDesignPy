"""Fixed-parent ambient mixed equilibrium and condensation; research only.

Independent derivation: docs/FIBER_BOWING_EQUILIBRIUM_SCOPE.md and
FIBER_BOWING_MIXED_SCOPE.md. No external solver algorithm is reproduced.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np

from ...core.errors import InputError, IntegrationError, NumericalFailure
from ..bowing.failure_diagnostics import (
    BowingRejectedTrial,
    BowingTrialLocation,
    rejected_strain_trial,
)
from ..coupled_elastic_bowing3d import _basic_vector
from ..enriched_section3d import _positive
from ..mixed.fiber_bowing3d import FiberBowingParent, MixedFiberBowing3D, _immutable


@dataclass(frozen=True, slots=True)
class BowingNewtonStep:
    iteration: int
    residual_inf: float
    singular_ratio: float
    rank: int
    step_fraction: float | None


class BowingEquilibriumFailure(RuntimeError):
    """Numerical failure only; no unconverged material trial is exposed."""

    def __init__(self, reason, history, rejected_trials=()):
        super().__init__(reason)
        self.reason = reason
        self.history = tuple(history)
        self.rejected_trials = tuple(rejected_trials)


@dataclass(frozen=True, slots=True, eq=False)
class FiberBowingEquilibrium:
    parent: FiberBowingParent
    trial_state: FiberBowingParent
    basic_deformation: np.ndarray
    internal_coordinates: np.ndarray
    basic_force: np.ndarray
    basic_tangent: np.ndarray
    station_strains: np.ndarray
    station_forces: np.ndarray
    extension_m: float
    axial_force_N: float
    history: tuple[BowingNewtonStep, ...]
    reduced_bubble_min_eigenvalue: float | None
    rejected_trials: tuple[BowingRejectedTrial, ...] = ()


def _spectrum(matrix):
    values = np.linalg.svd(matrix, compute_uv=False)
    ratio = float(values[-1] / values[0]) if values[0] > 0.0 else 0.0
    rank = int(np.count_nonzero(values > 1e-12 * values[0]))
    return ratio, rank


def _initial_coordinates(value, size):
    if value is None:
        return np.zeros(size)
    try:
        raw = np.asarray(value)
        if raw.shape != (size,) or raw.dtype.kind not in 'iuf':
            raise ValueError('finite real internal coordinates required')
        with np.errstate(over='ignore', invalid='ignore'):
            result = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('finite real internal coordinates required') from exc
    if not np.isfinite(result).all():
        raise ValueError('finite real internal coordinates required')
    return result


def solve_fiber_bowing(
    element,
    basic,
    parent,
    *,
    dt_s,
    initial_internal=None,
    max_iterations=50,
    recover_trial_strain=False,
):
    """Solve x=[b, eta, N] for prescribed basic d from a single immutable parent.

    The saddle-point Jacobian may be indefinite. A singular internal block is a
    numerical admission failure, not a physical collapse. Caller may adopt the
    returned trial as a subsequent parent, but no state is committed in this call.
    Optional witnessed strain rejection uses the existing bounded line search;
    initial assemblies and all other failure types retain the original policy.
    """
    if type(element) is not MixedFiberBowing3D:
        raise ValueError('mixed fiber bowing research element required')
    if type(max_iterations) is not int or not 0 <= max_iterations <= 50:
        raise ValueError('invalid iteration budget')
    if type(recover_trial_strain) is not bool:
        raise ValueError('recover_trial_strain must be bool')
    d = _basic_vector(basic)
    duration = _positive(dt_s, 'dt_s')
    scale = element.coordinate_scale
    nb = element.nz - 7
    x = _initial_coordinates(initial_internal, element.size - 7) / scale[7:]
    if not np.isfinite(x).all():
        raise ValueError('nonfinite scaled internal coordinates')
    history = []
    rejected = []

    def evaluate(coordinates, location):
        physical = coordinates * scale[7:]
        try:
            return element.assemble(
                d, physical[:nb], physical[nb:-1], physical[-1], parent, dt_s=duration
            )
        except (InputError, IntegrationError, NumericalFailure) as exc:
            exc.bowing_local_location = location
            exc.bowing_local_history = tuple(history)
            exc.bowing_rejected_trials = tuple(rejected)
            raise

    assembly = evaluate(x, BowingTrialLocation('initial', 0, None))
    for iteration in range(max_iterations + 1):
        r = assembly.scaled_residual[7:]
        J = assembly.scaled_jacobian
        A = J[7:, 7:]
        norm = float(np.linalg.norm(r, np.inf))
        ratio, rank = _spectrum(A)
        if ratio <= 1e-12:
            history.append(BowingNewtonStep(iteration, norm, ratio, rank, None))
            raise BowingEquilibriumFailure('SINGULAR_INTERNAL_BLOCK', history, rejected)
        if norm <= 1e-10:
            history.append(BowingNewtonStep(iteration, norm, ratio, rank, None))
            break
        if iteration == max_iterations:
            history.append(BowingNewtonStep(iteration, norm, ratio, rank, None))
            raise BowingEquilibriumFailure('INTERNAL_ITERATION_LIMIT', history, rejected)
        step = np.linalg.solve(A, -r)
        merit = np.linalg.norm(r)
        last_domain_error = None
        for j in range(20):
            fraction = 2.0 ** (-j)
            candidate = x + fraction * step
            try:
                trial = evaluate(candidate, BowingTrialLocation('line_search', iteration, fraction))
            except InputError as exc:
                record = rejected_strain_trial(exc) if recover_trial_strain else None
                if record is None:
                    raise
                rejected.append(record)
                last_domain_error = exc
                continue
            if np.linalg.norm(trial.scaled_residual[7:]) < merit:
                history.append(BowingNewtonStep(iteration, norm, ratio, rank, fraction))
                x, assembly = candidate, trial
                break
        else:
            history.append(BowingNewtonStep(iteration, norm, ratio, rank, None))
            raise BowingEquilibriumFailure(
                'INTERNAL_LINE_SEARCH_EXHAUSTED', history, rejected
            ) from last_domain_error

    # Condense in work-conjugate scaled coordinates, then restore physical units.
    K = J[:7, :7] - J[:7, 7:] @ np.linalg.solve(A, J[7:, :7])
    K = K * element.energy_scale_J / scale[:7, None] / scale[None, :7]
    if not np.isfinite(K).all():
        raise BowingEquilibriumFailure('NONFINITE_CONDENSED_TANGENT', history, rejected)
    eigenvalue = None
    if nb:
        D = A[nb:, nb:]
        if _spectrum(D)[0] > 1e-12:
            B = A[:nb, :nb] - A[:nb, nb:] @ np.linalg.solve(D, A[nb:, :nb])
            eigenvalue = float(np.linalg.eigvalsh((B + B.T) / 2)[0])
    trial_parent = FiberBowingParent(
        element, tuple(s.trial_state for s in assembly.section_results)
    )
    physical = x * scale[7:]
    return FiberBowingEquilibrium(
        parent,
        trial_parent,
        _immutable(d),
        _immutable(physical),
        _immutable(assembly.residual[:7]),
        _immutable(K),
        assembly.station_strains,
        _immutable(np.array([s.force_basic for s in assembly.section_results])),
        assembly.extension_m,
        float(physical[-1]),
        tuple(history),
        eigenvalue,
        tuple(rejected),
    )
