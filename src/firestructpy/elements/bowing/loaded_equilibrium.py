"""Fixed-parent loaded mixed bowing element; no production or global registration.

Independent virtual-work composition, see BOWING_LOADED_EQUILIBRIUM_SCOPE.md.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass

import numpy as np

from ...core.errors import InputError, IntegrationError, NumericalFailure
from ..bowing.distributed_work import BowingDistributedWork, _loads, distributed_bowing_work
from ..bowing.failure_diagnostics import (
    BowingRejectedTrial,
    BowingTrialLocation,
    rejected_strain_trial,
)
from ..bowing.loaded_failure_spectrum import attach_failure_spectrum
from ..bowing.transfer_policy import NativeTransferPolicy, TransferEstimate
from ..corotational3d import _skew
from ..enriched_section3d import _positive
from ..bowing.fiber_bowing_corotational3d import FiberBowingCorotational3D
from ..bowing.fiber_bowing_equilibrium3d import (
    BowingEquilibriumFailure,
    BowingNewtonStep,
    _initial_coordinates,
    _spectrum,
)
from ..bowing.fiber_bowing_history3d import BowingResearchScopeError, FiberBowingPathState
from ..fiber_corotational3d import basic_kinematics
from ..frame3d_reference import NodePose3D
from ..mixed.fiber_bowing3d import FiberBowingAssembly, FiberBowingParent, _immutable


@dataclass(frozen=True, slots=True, eq=False)
class LoadedBowingAssembly:
    material: FiberBowingAssembly
    load: BowingDistributedWork
    internal_generalized_force: np.ndarray
    residual: np.ndarray
    chart_hessian: np.ndarray
    spatial_tangent: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class LoadedBowingResponse:
    poses: tuple[NodePose3D, NodePose3D]
    base_state: FiberBowingPathState
    trial_state: FiberBowingPathState
    assembly: LoadedBowingAssembly
    net_nodal_force_N_Nm: np.ndarray
    chart_hessian: np.ndarray
    spatial_tangent: np.ndarray
    station_forces: np.ndarray
    mean_axial_force_N: float
    history: tuple[BowingNewtonStep, ...]
    reduced_bubble_min_eigenvalue: float | None
    rejected_trials: tuple[BowingRejectedTrial, ...] = ()
    transfer: TransferEstimate | None = None


def _prepare(element, pose_i, pose_j, parent, dt_s, start_N_m, end_N_m):
    if type(element) is not FiberBowingCorotational3D:
        raise ValueError('fiber bowing corotational research element required')
    element._history._validate_parent(parent)
    duration = _positive(dt_s, 'dt_s')
    if (
        not math.isfinite(parent.elapsed_s + duration)
        or parent.elapsed_s + duration <= parent.elapsed_s
    ):
        raise ValueError('unrepresentable elapsed time')
    if type(pose_i) is not NodePose3D or type(pose_j) is not NodePose3D:
        raise ValueError('node poses required')
    a, b = _loads(start_N_m, end_N_m)
    d, B, H = basic_kinematics(element.frame, pose_i, pose_j)
    el = element._history.element
    if abs(d[0] / el.length_m) > 0.01 or np.max(abs(d[[2, 3, 5, 6]])) > 0.2:
        raise BowingResearchScopeError('outside small-local-strain/slope research scope')
    T = np.zeros((el.size, el.size + 5))
    T[:7, :12] = B
    T[7:, 12:] = np.eye(el.size - 7)
    nb = el.nz - 7

    def evaluate(x):
        material = el.assemble(d, x[:nb], x[nb:-1], x[-1], parent.material_parent, dt_s=duration)
        load = distributed_bowing_work(
            element.frame,
            pose_i,
            pose_j,
            x,
            bubbles=el.bubbles,
            stations=len(el.rule),
            start_N_m=a,
            end_N_m=b,
        )
        internal = T.T @ material.residual
        r = internal - load.generalized_force
        chart = T.T @ material.jacobian @ T - load.chart_hessian
        chart[:12, :12] += np.einsum('a,aij->ij', material.residual[:7], H)
        spatial = chart.copy()
        for block in (slice(3, 6), slice(9, 12)):
            spatial[block, block] -= 0.5 * _skew(r[block])
        if not all(np.isfinite(v).all() for v in (internal, r, chart, spatial)):
            raise ValueError('nonfinite loaded mixed response')
        return LoadedBowingAssembly(
            material,
            load,
            _immutable(internal),
            _immutable(r),
            _immutable(chart),
            _immutable(spatial),
        )

    return el, d, duration, evaluate


def assemble_loaded_bowing(element, pose_i, pose_j, parent, internal, *, dt_s, start_N_m, end_N_m):
    """Uncondensed trial for [12 spatial, bubbles, eta, N]; not an accepted state."""
    el, _, _, evaluate = _prepare(element, pose_i, pose_j, parent, dt_s, start_N_m, end_N_m)
    if internal is None:
        raise ValueError('explicit internal trial required')
    return evaluate(_initial_coordinates(internal, el.size - 7))


def evaluate_loaded_bowing(
    element,
    pose_i,
    pose_j,
    parent,
    *,
    dt_s,
    start_N_m,
    end_N_m,
    max_iterations=50,
    recover_trial_strain=False,
    policy=None,
):
    """Solve the loaded internal saddle before condensation; no substeps or auto-commit.

    Use the existing strict rank, line-search and bubble admission policy.
    Optional witnessed strain rejection is restricted to local line-search trials.
    Failures are not collapse.
    """
    if type(max_iterations) is not int or not 0 <= max_iterations <= 50:
        raise ValueError('invalid iteration budget')
    if type(recover_trial_strain) is not bool:
        raise ValueError('recover_trial_strain must be bool')
    if policy is not None and (type(policy) is not NativeTransferPolicy or recover_trial_strain):
        raise ValueError('explicit transfer policy with recovery OFF required')
    transfer = None
    el, d, duration, evaluate = _prepare(element, pose_i, pose_j, parent, dt_s, start_N_m, end_N_m)
    scale, U = el.coordinate_scale[7:], el.energy_scale_J
    x = parent.internal_coordinates / scale
    history = []
    rejected = []
    assembly = None

    def fail(reason):
        exc = BowingEquilibriumFailure(reason, history, rejected)
        attach_failure_spectrum(exc, el, x, assembly, x)
        if policy is not None:
            exc.transfer = transfer
        return exc

    def trial(v, location):
        try:
            return evaluate(v * scale)
        except (InputError, IntegrationError, NumericalFailure) as exc:
            exc.bowing_local_location = location
            exc.bowing_local_history = tuple(history)
            exc.bowing_rejected_trials = tuple(rejected)
            attach_failure_spectrum(exc, el, v, assembly, x)
            raise

    assembly = trial(x, BowingTrialLocation('initial', 0, None))
    for iteration in range(max_iterations + 1):
        r = assembly.residual[12:] * scale / U
        J = assembly.chart_hessian
        A = J[12:, 12:] * scale[:, None] * scale[None, :] / U
        norm = float(np.linalg.norm(r, np.inf))
        ratio, rank = _spectrum(A)
        local_ok = norm <= 1e-10
        transfer = None
        if policy is not None and local_ok and ratio > 1e-12:
            # Scaled internal Newton solve, then physical end-wrench transfer.
            # The estimate is used only for stopping, never added to the force.
            estimate = -(J[:12, 12:] * scale) @ np.linalg.solve(A, r)
            if not np.isfinite(estimate).all():
                raise fail('TRANSFER_NONFINITE_ESTIMATE')
            transfer = policy.measure(estimate)
            if not all(math.isfinite(v) for v in transfer.norms):
                raise fail('TRANSFER_NONFINITE_ESTIMATE')
            local_ok = transfer.satisfied
        if ratio <= 1e-12 or iteration == max_iterations or local_ok:
            history.append(BowingNewtonStep(iteration, norm, ratio, rank, None))
            if ratio <= 1e-12:
                raise fail('SINGULAR_INTERNAL_BLOCK')
            if local_ok:
                break
            reason = 'TRANSFER_ITERATION_LIMIT' if policy is not None else 'INTERNAL_ITERATION_LIMIT'
            raise fail(reason)
        step = np.linalg.solve(A, -r)
        merit = np.linalg.norm(r)
        last_domain_error = None
        for j in range(20):
            fraction = 2.0 ** (-j)
            candidate = x + fraction * step
            if policy is not None and np.array_equal(candidate, x):
                continue
            try:
                response = trial(candidate, BowingTrialLocation('line_search', iteration, fraction))
            except InputError as exc:
                record = rejected_strain_trial(exc) if recover_trial_strain else None
                if record is None:
                    raise
                rejected.append(record)
                last_domain_error = exc
                continue
            if np.linalg.norm(response.residual[12:] * scale / U) < merit:
                history.append(BowingNewtonStep(iteration, norm, ratio, rank, fraction))
                x, assembly = candidate, response
                break
        else:
            history.append(BowingNewtonStep(iteration, norm, ratio, rank, None))
            reason = 'TRANSFER_STAGNATION' if policy is not None else 'INTERNAL_LINE_SEARCH_EXHAUSTED'
            raise fail(reason) from last_domain_error

    nb = el.nz - 7
    eigenvalue = None
    if nb:
        D = A[nb:, nb:]
        if _spectrum(D)[0] <= 1e-12:
            raise fail('BUBBLE_STABILITY_UNAVAILABLE')
        reduced = A[:nb, :nb] - A[:nb, nb:] @ np.linalg.solve(D, A[nb:, :nb])
        eigenvalue = float(np.linalg.eigvalsh((reduced + reduced.T) / 2)[0])
        if not math.isfinite(eigenvalue) or eigenvalue <= 0:
            raise fail('NONPOSITIVE_BUBBLE_HESSIAN')
    chart = J[:12, :12] - (J[:12, 12:] * scale) @ np.linalg.solve(
        A, scale[:, None] * J[12:, :12] / U
    )
    force = assembly.residual[:12]
    spatial = chart.copy()
    for block in (slice(3, 6), slice(9, 12)):
        spatial[block, block] -= 0.5 * _skew(force[block])
    if not all(np.isfinite(v).all() for v in (chart, spatial)):
        raise fail('NONFINITE_CONDENSED_TANGENT')
    physical = x * scale
    sections = assembly.material.section_results
    material = FiberBowingParent(el, tuple(s.trial_state for s in sections))
    accepted = FiberBowingPathState(
        element._history, _immutable(d), _immutable(physical), material, parent.elapsed_s + duration
    )
    return LoadedBowingResponse(
        (pose_i, pose_j),
        parent,
        accepted,
        assembly,
        _immutable(force),
        _immutable(chart),
        _immutable(spatial),
        _immutable(np.array([s.force_basic for s in sections])),
        float(physical[-1]),
        tuple(history),
        eigenvalue,
        tuple(rejected),
        transfer,
    )
